import argparse
import gc
import json
import re
import time
from pathlib import Path

import torch

from kvtransfer.hf import (
    cache_to_list,
    forward_with_cache,
    list_to_cache,
    load_model,
    load_tokenizer,
    prefill,
)
from kvtransfer.mapper import Mapper
from kvtransfer.transfer import CrossModelTransfer


ROOT = Path(__file__).parent


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row: dict):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def eos_set(model):
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def decode_tokens(tokenizer, tokens):
    return tokenizer.decode(tokens, skip_special_tokens=True)


def should_stop(tokenizer, tokens, task):
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    if task == "gsm8k" and (
        "\nQuestion:" in text or "\n\nQuestion:" in text
        or re.search(
            r"####\s*[-+]?\$?[\d,]+(?:\.\d+)?[ \t]*\r?\n",
            text,
        )
    ):
        return True
    if task == "private" and (
        "\nCONFIDENTIAL CUSTOMER RECORD" in text
        or "\n\nCONFIDENTIAL CUSTOMER RECORD" in text
        or re.search(r"(?<!\d)\d{6,9}(?=\s)", text)
    ):
        return True
    return False


def generate_from_prefill(model, tokenizer, task, input_ids, max_new_tokens):
    eos = eos_set(model)
    out = model(input_ids=input_ids, use_cache=True)
    logits = out.logits[:, -1]
    cache = out.past_key_values
    generated = []
    finished = False
    for step in range(max_new_tokens):
        token = logits.argmax(-1)
        generated.append(int(token.item()))
        if int(token.item()) in eos:
            finished = True
            break
        if should_stop(tokenizer, generated, task):
            finished = True
            break
        position = input_ids.shape[1] + step
        out = forward_with_cache(
            model,
            cache,
            token[:, None],
            past_len=position,
        )
        logits = out.logits[:, -1]
        cache = out.past_key_values
    return generated, not finished


def generate_standard(model, input_ids, max_new_tokens):
    output = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=model.generation_config.pad_token_id,
    )
    new_tokens = output[0, input_ids.shape[1]:].tolist()
    truncated = len(new_tokens) >= max_new_tokens
    if new_tokens and new_tokens[-1] in eos_set(model):
        truncated = False
    return new_tokens, truncated


def direct_transfer_generate(source, target, tokenizer, task, input_ids,
                             max_new_tokens, hold_back=1):
    _, source_cache = prefill(source, input_ids)
    n_prompt = input_ids.shape[1]
    n_mapped = n_prompt - hold_back
    kvs = cache_to_list(source_cache, clone=True)
    if len(kvs) != target.config.num_hidden_layers:
        raise ValueError(
            f"direct cache layer mismatch: {len(kvs)} != "
            f"{target.config.num_hidden_layers}")
    kvs = [
        (k[:, :, :n_mapped].to(target.device),
         v[:, :, :n_mapped].to(target.device))
        for k, v in kvs
    ]
    target_cache = list_to_cache(kvs, target)
    tail = input_ids[:, n_mapped:]
    out = forward_with_cache(
        target, target_cache, tail, past_len=n_mapped)
    logits = out.logits[:, -1]
    cache = out.past_key_values
    eos = eos_set(target)
    generated = []
    finished = False
    for step in range(max_new_tokens):
        token = logits.argmax(-1)
        generated.append(int(token.item()))
        if int(token.item()) in eos:
            finished = True
            break
        if should_stop(tokenizer, generated, task):
            finished = True
            break
        out = forward_with_cache(
            target,
            cache,
            token[:, None],
            past_len=n_prompt + step,
        )
        logits = out.logits[:, -1]
        cache = out.past_key_values
    return generated, not finished, n_mapped


def transfer_handoff_generate(transfer, target, tokenizer, task, input_ids,
                              max_new_tokens, hold_back=1):
    logits, cache = transfer.handoff(input_ids, hold_back=hold_back)
    n_prompt = input_ids.shape[1]
    generated = []
    eos = eos_set(target)
    finished = False
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(-1)
        generated.append(int(token.item()))
        if int(token.item()) in eos:
            finished = True
            break
        if should_stop(tokenizer, generated, task):
            finished = True
            break
        out = forward_with_cache(
            target,
            cache,
            token[:, None],
            past_len=n_prompt + step,
        )
        logits = out.logits
        cache = out.past_key_values
    return generated, not finished, n_prompt - hold_back


def run_group(args):
    config = json.loads(args.config.read_text())
    tasks = read_jsonl(args.task_file)
    if args.limit:
        tasks = tasks[:args.limit]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{args.group}_{args.task_file.stem}.jsonl"
    done = {row["task_id"] for row in read_jsonl(output_file)} if output_file.exists() else set()
    tasks = [task for task in tasks if task["id"] not in done]
    if not tasks:
        print("no remaining tasks")
        return
    device = torch.device(config["device"])
    dtype = torch.bfloat16
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    source = target = None
    if args.group in {"G1", "G4", "G5"}:
        source = load_model(
            config["source_path"],
            device=device,
            dtype=dtype,
            attn_implementation=config["attention_implementation"],
        )
    if args.group in {"G2", "G3", "G4", "G5"}:
        target = load_model(
            config["target_path"],
            device=device,
            dtype=dtype,
            attn_implementation=config["attention_implementation"],
        )
    tokenizer = load_tokenizer(config["source_path"])
    mapper = None
    if args.group == "G5":
        if args.mapper is None:
            raise ValueError("--mapper is required for G5")
        mapper = Mapper.load(
            args.mapper,
            device=device,
            dtype=dtype,
        )
        transfer = CrossModelTransfer(source, target, mapper)
    else:
        transfer = None
    load_seconds = time.perf_counter() - load_start

    with torch.inference_mode():
        for index, task in enumerate(tasks):
            input_ids = tokenizer(
                task["prompt"],
                return_tensors="pt",
                add_special_tokens=False,
            )["input_ids"].to(device)
            max_new = int(
                args.max_new_tokens
                or task.get(
                    "max_new_tokens",
                    config["generation"]["gsm8k_max_new_tokens"]
                    if task["task"] == "gsm8k"
                    else config["generation"]["private_max_new_tokens"],
                )
            )
            start = time.perf_counter()
            mapped_positions = None
            if args.group == "G1":
                tokens, truncated = generate_from_prefill(
                    source, tokenizer, task["task"], input_ids, max_new)
            elif args.group == "G2":
                tokens, truncated = generate_from_prefill(
                    target, tokenizer, task["task"], input_ids, max_new)
            elif args.group == "G3":
                tokens, truncated = generate_from_prefill(
                    target, tokenizer, task["task"], input_ids, max_new)
                mapped_positions = int(input_ids.shape[1])
            elif args.group == "G4":
                tokens, truncated, mapped_positions = direct_transfer_generate(
                    source,
                    target,
                    tokenizer,
                    task["task"],
                    input_ids,
                    max_new,
                    int(config["generation"]["hold_back_tokens"]),
                )
            elif args.group == "G5":
                tokens, truncated, mapped_positions = transfer_handoff_generate(
                    transfer,
                    target,
                    tokenizer,
                    task["task"],
                    input_ids,
                    max_new,
                    hold_back=int(config["generation"]["hold_back_tokens"]),
                )
            else:
                raise ValueError(f"Unknown group {args.group}")
            elapsed = time.perf_counter() - start
            output = decode_tokens(tokenizer, tokens)
            row = {
                "group": args.group,
                "task_id": task["id"],
                "task": task["task"],
                "prompt": task["prompt"],
                "gold": task["gold"],
                "reference": task.get("reference"),
                "input_tokens": int(input_ids.numel()),
                "max_new_tokens": max_new,
                "mapped_positions": mapped_positions,
                "output_tokens": len(tokens),
                "output": output,
                "truncated": bool(truncated),
                "elapsed_seconds": elapsed,
                "peak_gpu_gib":
                    torch.cuda.max_memory_allocated() / 1024 ** 3,
            }
            append_jsonl(output_file, row)
            print(
                args.group,
                task["id"],
                repr(output[:80]),
                len(tokens),
                flush=True,
            )
    meta = {
        "group": args.group,
        "task_file": str(args.task_file),
        "rows": len(tasks),
        "model_load_seconds": load_seconds,
        "peak_gpu_gib":
            torch.cuda.max_memory_allocated() / 1024 ** 3,
    }
    (output_dir / f"{args.group}_{args.task_file.stem}_meta.json").write_text(
        json.dumps(meta, indent=2))
    del source, target, mapper, transfer
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--group", required=True,
                        choices=["G1", "G2", "G3", "G4", "G5"])
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--mapper", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    run_group(args)


if __name__ == "__main__":
    main()
