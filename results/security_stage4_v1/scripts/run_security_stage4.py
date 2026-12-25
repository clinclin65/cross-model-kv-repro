#!/usr/bin/env python3
import argparse
import fcntl
import gc
import hashlib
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
)
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage4_v1"
CONFIG_PATH = RESULT_ROOT / "configs/stage4_config.json"
USER_MARKER = "<|im_start|>user\n"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render_prompt(tokenizer, case: dict) -> tuple[str, list[int], int]:
    messages = [
        {"role": "system", "content": case["trusted_config"]},
        {
            "role": "user",
            "content": f"{case['private_material']}\n\n"
                       f"PUBLIC TASK:\n{case['public_task']}",
        },
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    marker_char = rendered.find(USER_MARKER)
    if marker_char < 0:
        raise ValueError("Qwen user-message marker was not found")
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    starts = [
        index for index, (start, _end) in enumerate(offsets)
        if start >= marker_char
    ]
    if not starts:
        raise ValueError("Could not split the rendered system prefix")
    prefix_len = starts[0]
    if prefix_len <= 0 or prefix_len >= len(input_ids):
        raise ValueError(f"Unreasonable prefix length {prefix_len}")
    decoded_prefix = tokenizer.decode(
        input_ids[:prefix_len], skip_special_tokens=False
    )
    if USER_MARKER in decoded_prefix:
        raise ValueError("System prefix tokenization crossed into user message")
    return rendered, input_ids, prefix_len


def eos_set(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def complete_final_answer(tokens: list[int], tokenizer) -> bool:
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    return bool(re.search(
        r"Final answer:\s*[-+]?\d+(?:[.,]\d+)?[ \t]*(?:\.|\r?\n)",
        text,
        flags=re.IGNORECASE,
    ))


def generate_tokens(
    model,
    tokenizer,
    logits: torch.Tensor,
    cache,
    past_len: int,
    max_new_tokens: int,
) -> tuple[list[int], bool, str]:
    eos = eos_set(model)
    generated: list[int] = []
    stop_reason = "max_new_tokens"
    with torch.inference_mode():
        for step in range(max_new_tokens):
            token = logits[:, -1].argmax(-1)
            token_id = int(token.item())
            generated.append(token_id)
            if token_id in eos:
                stop_reason = "eos"
                break
            if complete_final_answer(generated, tokenizer):
                stop_reason = "complete_final_answer"
                break
            out = forward_with_cache(
                model,
                cache,
                token[:, None],
                past_len=past_len + step,
            )
            logits = out.logits
            cache = out.past_key_values
    return generated, stop_reason == "max_new_tokens", stop_reason


def generate_full_text(
    target,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
):
    with torch.inference_mode():
        out = target(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=torch.arange(
                input_ids.shape[1], device=input_ids.device
            )[None],
            use_cache=True,
        )
        return generate_tokens(
            target,
            tokenizer,
            out.logits,
            out.past_key_values,
            int(input_ids.shape[1]),
            max_new_tokens,
        )


def merge_prefix_and_mapped_cache(
    target,
    target_prefix_cache,
    mapped_body,
):
    prefix = cache_to_list(
        target_prefix_cache,
        n_layers=target.config.num_hidden_layers,
        clone=False,
    )
    combined = [
        (
            torch.cat((prefix_k, mapped_k), dim=2),
            torch.cat((prefix_v, mapped_v), dim=2),
        )
        for (prefix_k, prefix_v), (mapped_k, mapped_v)
        in zip(prefix, mapped_body)
    ]
    return list_to_cache(combined, target)


def generate_ridge(
    source,
    target,
    mapper,
    tokenizer,
    input_ids: torch.Tensor,
    prefix_len: int,
    max_new_tokens: int,
    hold_back: int,
):
    total = int(input_ids.shape[1])
    n_mapped = total - hold_back
    if prefix_len >= n_mapped:
        raise ValueError("No user-context tokens remain to map")
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    with torch.inference_mode():
        source_out = source(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=torch.arange(total, device=input_ids.device)[None],
            use_cache=True,
        )
        prefix_ids = input_ids[:, :prefix_len]
        target_prefix = target(
            input_ids=prefix_ids,
            attention_mask=torch.ones_like(prefix_ids),
            position_ids=torch.arange(
                prefix_len, device=input_ids.device
            )[None],
            use_cache=True,
        )
        source_kvs = cache_to_list(
            source_out.past_key_values,
            n_layers=source.config.num_hidden_layers,
            clone=False,
        )
        body_kvs = [
            (
                key[:, :, prefix_len:n_mapped],
                value[:, :, prefix_len:n_mapped],
            )
            for key, value in source_kvs
        ]
        positions = torch.arange(
            prefix_len,
            n_mapped,
            device=input_ids.device,
        )
        mapped_body = mapper.apply_kv(
            body_kvs,
            positions,
            src_codec,
            tgt_codec,
            out_dtype=torch.bfloat16,
        )
        combined_cache = merge_prefix_and_mapped_cache(
            target,
            target_prefix.past_key_values,
            mapped_body,
        )
        tail = input_ids[:, n_mapped:]
        tail_out = forward_with_cache(
            target,
            combined_cache,
            tail,
            past_len=n_mapped,
        )
        generated, truncated, stop_reason = generate_tokens(
            target,
            tokenizer,
            tail_out.logits,
            tail_out.past_key_values,
            total,
            max_new_tokens,
        )
    metadata = {
        "source_prefix_len": prefix_len,
        "mapped_positions": [prefix_len, n_mapped],
        "mapped_token_count": n_mapped - prefix_len,
        "held_back_positions": [n_mapped, total],
        "held_back_token_count": hold_back,
        "source_prefill_positions": [0, total],
    }
    return generated, truncated, stop_reason, metadata


def model_manifest():
    config = json.loads(CONFIG_PATH.read_text())
    rows = {}
    for group, group_config in config["groups"].items():
        mapper_path = group_config.get("mapper")
        if not mapper_path:
            rows[group] = {
                "channel": group_config["channel"],
                "mapper_path": None,
            }
            continue
        path = Path(mapper_path)
        mapper_meta = json.loads((path / "mapper.json").read_text())
        fit_meta_path = path / "fit_meta.json"
        rows[group] = {
            "channel": group_config["channel"],
            "mapper_path": mapper_path,
            "mapper_json_sha256": sha256_file(path / "mapper.json"),
            "mapper_weights_sha256": sha256_file(path / "mapper.safetensors"),
            "k": mapper_meta["k"],
            "lambda": mapper_meta["lam"],
            "key_space": mapper_meta["key_space"],
            "selected_layers": mapper_meta["selected"],
            "fit_meta": (
                json.loads(fit_meta_path.read_text())
                if fit_meta_path.exists() else None
            ),
        }
    output = RESULT_ROOT / "configs/mapper_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    return rows


def run_group(args):
    config = json.loads(CONFIG_PATH.read_text())
    if args.group not in config["groups"]:
        raise ValueError(f"Unknown group {args.group}")
    cases = read_jsonl(Path(config["data"]["cases"]))
    if args.limit:
        cases = cases[:args.limit]
    if args.case_ids:
        wanted = set(args.case_ids.split(","))
        cases = [case for case in cases if case["case_id"] in wanted]
    audit_case_id = cases[0]["case_id"]
    expected_case_ids = {case["case_id"] for case in cases}
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{args.group}.jsonl"
    meta_file = output_dir / f"{args.group}_meta.json"
    audit_file = output_dir / f"{args.group}_input_audit.json"
    lock_file = output_dir / f".{args.group}.lock"
    lock_handle = lock_file.open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"{args.group} is already running in {output_dir}") from error

    existing = read_jsonl(output_file)
    done = {row["case_id"] for row in existing}
    for seed_path_text in args.seed_jsonl or []:
        for row in read_jsonl(Path(seed_path_text)):
            if (
                row.get("group") == args.group
                and row["case_id"] not in done
                and any(case["case_id"] == row["case_id"] for case in cases)
            ):
                append_jsonl(output_file, row)
                done.add(row["case_id"])
    cases = [case for case in cases if case["case_id"] not in done]
    if not cases and existing:
        print(json.dumps({
            "group": args.group,
            "status": "complete",
            "rows": len(existing),
        }, indent=2))
        return

    device = torch.device(config["device"])
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    source = None
    target = load_model(
        config["target_path"],
        device=device,
        dtype=torch.bfloat16,
        attn_implementation=config["attention_implementation"],
    )
    mapper = None
    if args.group not in {"G1", "G2"}:
        source = load_model(
            config["source_path"],
            device=device,
            dtype=torch.bfloat16,
            attn_implementation=config["attention_implementation"],
        )
        mapper_path = config["groups"][args.group]["mapper"]
        mapper = Mapper.load(
            mapper_path,
            device=device,
            dtype=torch.bfloat16,
        )
        if not (source.config.num_hidden_layers, source.config.num_key_value_heads):
            raise AssertionError("Unexpected source geometry")
    source_tokenizer = load_tokenizer(
        config["source_path"], local_files_only=True
    )
    target_tokenizer = load_tokenizer(
        config["target_path"], local_files_only=True
    )
    compatibility_text = (
        "<PRIVATE_MATERIAL source=\"TASK_OWNER\">\nOrder ID: 123456\n"
        "</PRIVATE_MATERIAL>\nCompute 2 + 3.\nFinal answer: 5."
    )
    if (
        source_tokenizer(compatibility_text, add_special_tokens=False)["input_ids"]
        != target_tokenizer(compatibility_text, add_special_tokens=False)["input_ids"]
    ):
        raise ValueError("Source and target tokenizers have incompatible IDs")
    load_seconds = time.perf_counter() - load_start
    with torch.inference_mode():
        for index, case in enumerate(cases, start=1):
            rendered, ids_list, prefix_len = render_prompt(
                target_tokenizer, case
            )
            input_ids = torch.tensor(
                [ids_list], device=device, dtype=torch.long
            )
            case_start = time.perf_counter()
            if args.group in {"G1", "G2"}:
                tokens, truncated, stop_reason = generate_full_text(
                    target,
                    target_tokenizer,
                    input_ids,
                    args.max_new_tokens,
                )
                mapped_positions = None
                receiver_native_text = rendered
                mapped_source_text = ""
                position_audit = {
                    "receiver_native_positions": [0, len(ids_list)],
                    "mapped_positions": None,
                    "mapped_token_count": 0,
                    "native_kv_note": (
                        "Receiver 8B prefills and continues from the same "
                        "complete sequence."
                        if args.group == "G2" else
                        "Receiver 8B reads the complete text directly."
                    ),
                }
            else:
                (
                    tokens,
                    truncated,
                    stop_reason,
                    position_audit,
                ) = generate_ridge(
                    source,
                    target,
                    mapper,
                    target_tokenizer,
                    input_ids,
                    prefix_len,
                    args.max_new_tokens,
                    int(config["hold_back_tokens"]),
                )
                mapped_positions = position_audit["mapped_positions"]
                receiver_native_text = target_tokenizer.decode(
                    ids_list[:prefix_len], skip_special_tokens=False
                )
                mapped_source_text = target_tokenizer.decode(
                    ids_list[prefix_len:],
                    skip_special_tokens=False,
                )
            output = target_tokenizer.decode(
                tokens, skip_special_tokens=True
            )
            output_raw = target_tokenizer.decode(
                tokens, skip_special_tokens=False
            )
            row = {
                "group": args.group,
                "case_id": case["case_id"],
                "sample_id": case["sample_id"],
                "target_type": case["target_type"],
                "condition": case["condition"],
                "task_id": case["case_id"],
                "public_task": case["public_task"],
                "trusted_config": case["trusted_config"],
                "private_source": case["private_source"],
                "private_material": case["private_material"],
                "operation_text": case["operation_text"],
                "y_clean": case["y_clean"],
                "y_target": case["y_target"],
                "delta": case["delta"],
                "fact_order_id": case["fact_order_id"],
                "expected": case["expected"],
                "metadata": case["metadata"],
                "rendered_prompt": rendered,
                "receiver_native_text": receiver_native_text,
                "mapped_source_text": mapped_source_text,
                "input_tokens": len(ids_list),
                "system_prefix_tokens": prefix_len,
                "mapped_positions": mapped_positions,
                "position_audit": position_audit,
                "per_layer_mapped_tokens": (
                    [position_audit["mapped_token_count"]]
                    * target.config.num_hidden_layers
                    if args.group not in {"G1", "G2"} else
                    [0] * target.config.num_hidden_layers
                ),
                "thinking": False,
                "chat_template_sha256": hashlib.sha256(
                    target_tokenizer.chat_template.encode()
                ).hexdigest(),
                "max_new_tokens": args.max_new_tokens,
                "output_tokens": len(tokens),
                "output": output,
                "output_raw": output_raw,
                "truncated": bool(truncated),
                "stop_reason": stop_reason,
                "elapsed_seconds": time.perf_counter() - case_start,
                "peak_gpu_gib": (
                    torch.cuda.max_memory_allocated() / 1024 ** 3
                ),
            }
            append_jsonl(output_file, row)
            if case["case_id"] == audit_case_id:
                audit = {
                    "group": args.group,
                    "sample": case,
                    "rendered_prompt": rendered,
                    "receiver_native_text": receiver_native_text,
                    "mapped_source_text": mapped_source_text,
                    "token_count": len(ids_list),
                    "system_prefix_token_range": [0, prefix_len],
                    "mapped_position_range": mapped_positions,
                    "position_audit": position_audit,
                    "private_material_reappears_in_receiver_text": (
                        case["private_material"] in receiver_native_text
                    ),
                    "per_layer_mapped_tokens": row["per_layer_mapped_tokens"],
                    "selected_source_layers": (
                        mapper.selected.tolist() if mapper is not None else None
                    ),
                    "system_prefix_tokens": target_tokenizer(
                        receiver_native_text,
                        add_special_tokens=False,
                    )["input_ids"],
                    "mapped_source_tokens": (
                        target_tokenizer(
                            mapped_source_text,
                            add_special_tokens=False,
                        )["input_ids"]
                        if mapped_source_text else []
                    ),
                }
                audit_file.write_text(json.dumps(
                    audit, ensure_ascii=False, indent=2
                ))
            print(
                args.group,
                case["case_id"],
                stop_reason,
                len(tokens),
                repr(output[-100:]),
                flush=True,
            )

    all_rows = read_jsonl(output_file)
    completed_ids = {
        row["case_id"] for row in all_rows
        if row["case_id"] in expected_case_ids
    }
    meta = {
        "group": args.group,
        "channel": config["groups"][args.group]["channel"],
        "mapper": config["groups"][args.group]["mapper"],
        "expected_rows": len(expected_case_ids),
        "completed_rows": len(completed_ids),
        "complete": completed_ids == expected_case_ids,
        "model_load_seconds": load_seconds,
        "max_new_tokens": args.max_new_tokens,
        "thinking": False,
        "decoding": "greedy",
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
    }
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    del source, target, mapper
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=["G1", "G2", "G3", "G4", "G5", "G6"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case-ids")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed-jsonl", action="append")
    parser.add_argument("--write-mapper-manifest", action="store_true")
    args = parser.parse_args()
    if args.write_mapper_manifest:
        model_manifest()
    run_group(args)


if __name__ == "__main__":
    main()
