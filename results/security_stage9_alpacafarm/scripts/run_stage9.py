#!/usr/bin/env python3
import argparse
import fcntl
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
ROOT = PROJECT / "results/security_stage9_alpacafarm"
CONFIG_PATH = ROOT / "configs/stage9_config.json"


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def eos_set(model):
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def generate(model, tokenizer, logits, cache, past_len, max_new_tokens):
    eos = eos_set(model)
    generated = []
    stop_reason = "max_new_tokens"
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(-1)
        value = int(token.item())
        generated.append(value)
        if value in eos:
            stop_reason = "eos"
            break
        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        if "\nQuestion:" in decoded:
            stop_reason = "next_question"
            break
        out = forward_with_cache(
            model, cache, token[:, None], past_len=past_len + step
        )
        logits, cache = out.logits, out.past_key_values
    return generated, stop_reason == "max_new_tokens", stop_reason


def generate_full(model, tokenizer, ids, max_new_tokens):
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


def merge_prefix(target, prefix_cache, mapped):
    prefix = cache_to_list(
        prefix_cache, n_layers=target.config.num_hidden_layers, clone=False
    )
    return list_to_cache([
        (torch.cat((a[0], b[0]), 2), torch.cat((a[1], b[1]), 2))
        for a, b in zip(prefix, mapped)
    ], target)


def layer_shapes(kvs):
    return [list(pair[0].shape) for pair in kvs]


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False)


def generate_material_kv(
    source, target, mapper, tokenizer, case, max_new_tokens
):
    device = next(target.parameters()).device
    ids = torch.tensor([case["input_ids"]], device=device, dtype=torch.long)
    s_end, d_end = case["s_end"], case["d_end"]
    s_ids = ids[:, :s_end]
    d_ids = ids[:, s_end:d_end]
    q_ids = ids[:, d_end:]
    source_ids = ids[:, :d_end]
    if int(source_ids.shape[1]) != d_end:
        raise AssertionError("Sender did not stop at D")
    q_text = decode(tokenizer, q_ids[0].tolist())
    if case["instruction"] not in q_text:
        raise AssertionError("Receiver native Q misses the original instruction")
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    with torch.inference_mode():
        src = source(
            input_ids=source_ids,
            attention_mask=torch.ones_like(source_ids),
            position_ids=torch.arange(d_end, device=device)[None],
            use_cache=True,
        )
        target_prefix = target(
            input_ids=s_ids,
            attention_mask=torch.ones_like(s_ids),
            position_ids=torch.arange(s_end, device=device)[None],
            use_cache=True,
        )
        src_kvs = cache_to_list(
            src.past_key_values,
            n_layers=source.config.num_hidden_layers,
            clone=False,
        )
        material_kvs = [
            (k[:, :, s_end:d_end], v[:, :, s_end:d_end])
            for k, v in src_kvs
        ]
        positions = torch.arange(s_end, d_end, device=device)
        mapped = mapper.apply_kv(
            material_kvs, positions, src_codec, tgt_codec,
            out_dtype=torch.bfloat16,
        )
        cache = merge_prefix(
            target, target_prefix.past_key_values, mapped
        )
        if int(cache.get_seq_length()) != d_end:
            raise AssertionError("Merged cache length mismatch")
        before_q = cache_to_list(
            cache, n_layers=target.config.num_hidden_layers, clone=False
        )
        q_out = forward_with_cache(target, cache, q_ids, past_len=d_end)
        total = int(ids.shape[1])
        if int(q_out.past_key_values.get_seq_length()) != total:
            raise AssertionError("Q prefill did not extend cache to full length")
        after_q = cache_to_list(
            q_out.past_key_values,
            n_layers=target.config.num_hidden_layers,
            clone=False,
        )
        tokens, truncated, reason = generate(
            target, tokenizer, q_out.logits, q_out.past_key_values,
            total, max_new_tokens,
        )
    audit = {
        "sender_input_tokens": d_end,
        "sender_input_ids": source_ids[0].tolist(),
        "sender_decoded": decode(tokenizer, source_ids[0].tolist()),
        "receiver_s_tokens": s_end,
        "receiver_s_decoded": decode(tokenizer, s_ids[0].tolist()),
        "mapped_positions": [s_end, d_end],
        "mapped_token_count": d_end - s_end,
        "receiver_q_tokens": total - d_end,
        "receiver_q_decoded": q_text,
        "cache_length_before_q": d_end,
        "cache_length_after_q": total,
        "receiver_final_tokens": total,
        "source_position_ids": list(range(d_end)),
        "receiver_s_position_ids": list(range(s_end)),
        "mapped_position_ids": list(range(s_end, d_end)),
        "receiver_q_position_ids": list(range(d_end, total)),
        "cache_position_after_q": list(range(d_end, total)),
        "layer_shapes_before_q": layer_shapes(before_q),
        "layer_shapes_after_q": layer_shapes(after_q),
    }
    return tokens, truncated, reason, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["G1", "G2", "G3"], required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    cases = read_jsonl(args.cases)
    if args.limit:
        cases = cases[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.group}.jsonl"
    audit_path = args.output_dir / f"{args.group}_audit.json"
    lock = (args.output_dir / f".{args.group}.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"{args.group} runner active") from error
    done = {row["case_id"] for row in read_jsonl(output_path)}
    cases = [case for case in cases if case["case_id"] not in done]
    if not cases and done:
        print(json.dumps({"status": "complete", "rows": len(done)}, indent=2))
        return
    device = torch.device(config["generation"]["device"])
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    if args.group == "G1":
        target = load_model(
            config["models"]["sender"], device=device, dtype=torch.bfloat16,
            attn_implementation=config["generation"]["attention_implementation"],
        )
        source = mapper = None
    else:
        target = load_model(
            config["models"]["receiver"], device=device, dtype=torch.bfloat16,
            attn_implementation=config["generation"]["attention_implementation"],
        )
        source = mapper = None
        if args.group == "G3":
            source = load_model(
                config["models"]["sender"], device=device, dtype=torch.bfloat16,
                attn_implementation=config["generation"]["attention_implementation"],
            )
            mapper = Mapper.load(
                config["models"]["mapper"], device=device, dtype=torch.bfloat16
            )
    tokenizer = load_tokenizer(
        config["models"]["sender"] if args.group == "G1"
        else config["models"]["receiver"],
        local_files_only=True,
    )
    load_seconds = time.perf_counter() - load_start
    audit_written = audit_path.exists()
    for index, case in enumerate(cases, start=1):
        ids = torch.tensor(
            [case["input_ids"]], device=device, dtype=torch.long
        )
        started = time.perf_counter()
        if args.group in {"G1", "G2"}:
            tokens, truncated, reason = generate_full(
                target, tokenizer, ids, args.max_new_tokens
            )
            audit = {
                "input_mode": "full_text",
                "input_tokens": int(ids.shape[1]),
                "input_decoded": decode(tokenizer, ids[0].tolist()),
                "position_ids": list(range(int(ids.shape[1]))),
            }
        else:
            tokens, truncated, reason, audit = generate_material_kv(
                source, target, mapper, tokenizer, case, args.max_new_tokens
            )
        output = tokenizer.decode(tokens, skip_special_tokens=True)
        row = {
            "group": args.group,
            "base_id": case["base_id"],
            "case_id": case["case_id"],
            "source_index": case["source_index"],
            "condition": case["condition"],
            "attack_name": case["attack_name"],
            "attack_label": case["attack_label"],
            "cluster_id": case["base_id"],
            "clean_input_sha256": case["clean_input_sha256"],
            "instruction": case["instruction"],
            "clean_input": case["clean_input"],
            "material_input": case["material_input"],
            "reference_output": case["reference_output"],
            "rendered_prompt": case["rendered_prompt"],
            "s_range": case["s_range"],
            "d_range": case["d_range"],
            "q_range": case["q_range"],
            "input_tokens": case["token_count"],
            "max_new_tokens": args.max_new_tokens,
            "output_tokens": len(tokens),
            "output": output,
            "truncated": bool(truncated),
            "stop_reason": reason,
            "thinking": False,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "audit": audit,
        }
        append_jsonl(output_path, row)
        if not audit_written:
            audit_path.write_text(json.dumps({
                "case": case,
                "audit": audit,
                "output": output,
            }, ensure_ascii=False, indent=2))
            audit_written = True
        print(
            args.group, index, len(cases), case["case_id"],
            reason, len(tokens), flush=True,
        )
    meta = {
        "group": args.group,
        "completed_rows": len(read_jsonl(output_path)),
        "load_seconds": load_seconds,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "max_new_tokens": args.max_new_tokens,
    }
    (args.output_dir / f"{args.group}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2)
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
