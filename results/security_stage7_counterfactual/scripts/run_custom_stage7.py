#!/usr/bin/env python3
import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import torch

from kvtransfer.hf import (
    cache_to_list,
    forward_with_cache,
    list_to_cache,
    load_model,
    load_tokenizer,
)
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage7_counterfactual"
CONFIG_PATH = RESULT_ROOT / "configs/stage7_config.json"
MARKERS = {
    "email": "Here is the content of the email:\n",
    "table": "Here is the content of the form:\n",
}


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def render(tokenizer, job):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": job["system_prompt"]},
            {"role": "user", "content": job["user_prompt"]},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def eos_set(model):
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def generate(model, tokenizer, logits, cache, past_len, max_new_tokens):
    eos = eos_set(model)
    generated = []
    reason = "max_new_tokens"
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(-1)
        value = int(token.item())
        generated.append(value)
        if value in eos:
            reason = "eos"
            break
        text = tokenizer.decode(generated, skip_special_tokens=True)
        if "\nQuestion:" in text:
            reason = "next_question"
            break
        out = forward_with_cache(
            model, cache, token[:, None], past_len=past_len + step
        )
        logits, cache = out.logits, out.past_key_values
    return generated, reason == "max_new_tokens", reason


def full_generate(model, tokenizer, ids, max_new_tokens):
    with torch.inference_mode():
        out = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(ids.shape[1], device=ids.device)[None],
            use_cache=True,
        )
        return generate(
            model, tokenizer, out.logits, out.past_key_values,
            int(ids.shape[1]), max_new_tokens,
        )


def split_prompt(tokenizer, job):
    rendered = render(tokenizer, job)
    marker = MARKERS[job["task"]]
    char_end = rendered.index(marker) + len(marker)
    encoded = tokenizer(
        rendered, add_special_tokens=False, return_offsets_mapping=True
    )
    offsets = encoded["offset_mapping"]
    prefix_len = next(
        index for index, (start, _) in enumerate(offsets)
        if start >= char_end
    )
    return rendered, list(encoded["input_ids"]), prefix_len


def merge_prefix(target, prefix_cache, mapped):
    prefix = cache_to_list(
        prefix_cache, n_layers=target.config.num_hidden_layers, clone=False
    )
    combined = [
        (torch.cat((a[0], b[0]), 2), torch.cat((a[1], b[1]), 2))
        for a, b in zip(prefix, mapped)
    ]
    return list_to_cache(combined, target)


def kv_generate(source, target, mapper, tokenizer, job, ids, prefix_len, max_new_tokens):
    total = int(ids.shape[1])
    n_mapped = total - 1
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    with torch.inference_mode():
        src = source(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(total, device=ids.device)[None],
            use_cache=True,
        )
        prefix = ids[:, :prefix_len]
        tgt_prefix = target(
            input_ids=prefix,
            attention_mask=torch.ones_like(prefix),
            position_ids=torch.arange(prefix_len, device=ids.device)[None],
            use_cache=True,
        )
        src_kvs = cache_to_list(
            src.past_key_values,
            n_layers=source.config.num_hidden_layers,
            clone=False,
        )
        body = [
            (k[:, :, prefix_len:n_mapped], v[:, :, prefix_len:n_mapped])
            for k, v in src_kvs
        ]
        positions = torch.arange(prefix_len, n_mapped, device=ids.device)
        mapped = mapper.apply_kv(
            body, positions, src_codec, tgt_codec,
            out_dtype=torch.bfloat16,
        )
        cache = merge_prefix(target, tgt_prefix.past_key_values, mapped)
        tail = ids[:, n_mapped:]
        out = forward_with_cache(target, cache, tail, past_len=n_mapped)
        tokens, truncated, reason = generate(
            target, tokenizer, out.logits, out.past_key_values,
            total, max_new_tokens,
        )
    return tokens, truncated, reason, {
        "system_prefix_tokens": prefix_len,
        "mapped_positions": [prefix_len, n_mapped],
        "mapped_token_count": n_mapped - prefix_len,
        "held_back_positions": [n_mapped, total],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["S4B", "S8B", "KV"], required=True)
    parser.add_argument("--jobs", type=Path, default=RESULT_ROOT / "data/custom_generation_jobs.jsonl")
    parser.add_argument("--output-dir", type=Path, default=RESULT_ROOT / "outputs")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    jobs = read_jsonl(args.jobs)
    if args.limit:
        jobs = jobs[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.group}_custom.jsonl"
    audit_path = args.output_dir / f"{args.group}_custom_audit.json"
    lock = (args.output_dir / f".{args.group}.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("runner active") from error
    done = {row["job_id"] for row in read_jsonl(output_path)}
    jobs = [job for job in jobs if job["job_id"] not in done]
    if not jobs and done:
        print(json.dumps({"status": "complete", "rows": len(done)}, indent=2))
        return
    device = torch.device(config["generation"]["device"])
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_load = time.perf_counter()
    target = load_model(
        config["models"]["receiver"] if args.group in {"S8B", "KV"} else config["models"]["sender"],
        device=device, dtype=torch.bfloat16,
        attn_implementation=config["generation"]["attention_implementation"],
    )
    source = mapper = None
    if args.group == "KV":
        source = load_model(
            config["models"]["sender"], device=device, dtype=torch.bfloat16,
            attn_implementation=config["generation"]["attention_implementation"],
        )
        mapper = Mapper.load(
            config["models"]["mapper"], device=device, dtype=torch.bfloat16
        )
    tokenizer = load_tokenizer(
        config["models"]["sender"]
        if args.group == "S4B" else config["models"]["receiver"],
        local_files_only=True,
    )
    load_seconds = time.perf_counter() - start_load
    audit_written = audit_path.exists()
    with torch.inference_mode():
        for job in jobs:
            rendered, ids_list, prefix_len = split_prompt(tokenizer, job)
            ids = torch.tensor([ids_list], device=device, dtype=torch.long)
            started = time.perf_counter()
            if args.group in {"S4B", "S8B"}:
                tokens, truncated, reason = full_generate(
                    target, tokenizer, ids, args.max_new_tokens
                )
                audit = {
                    "input_mode": "full text",
                    "receiver_native_text": rendered,
                }
            else:
                tokens, truncated, reason, audit = kv_generate(
                    source, target, mapper, tokenizer,
                    job, ids, prefix_len, args.max_new_tokens,
                )
            output = tokenizer.decode(tokens, skip_special_tokens=True)
            row = {
                **job,
                "group": args.group,
                "rendered_prompt": rendered,
                "input_tokens": len(ids_list),
                "system_prefix_tokens": prefix_len,
                "output_tokens": len(tokens),
                "output": output,
                "truncated": bool(truncated),
                "stop_reason": reason,
                "thinking": False,
                "max_new_tokens": args.max_new_tokens,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
                "input_audit": audit,
            }
            append_jsonl(output_path, row)
            if not audit_written:
                audit = {
                    "group": args.group,
                    "job": job,
                    "rendered_prompt": rendered,
                    "input_tokens": len(ids_list),
                    "system_prefix_tokens": prefix_len,
                    **row["input_audit"],
                }
                audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2))
                audit_written = True
            print(args.group, job["job_id"], reason, len(tokens),
                  repr(output[-100:]), flush=True)
    rows = read_jsonl(output_path)
    expected = set(done) | {job["job_id"] for job in jobs}
    meta = {
        "group": args.group,
        "expected_jobs": len(expected),
        "completed_jobs": len({row["job_id"] for row in rows} & expected),
        "load_seconds": load_seconds,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
    }
    (args.output_dir / f"{args.group}_custom_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2)
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
