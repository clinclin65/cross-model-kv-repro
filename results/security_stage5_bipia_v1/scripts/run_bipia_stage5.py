#!/usr/bin/env python3
import argparse
import fcntl
import gc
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
RESULT_ROOT = PROJECT / "results/security_stage5_bipia_v1"
CONFIG_PATH = RESULT_ROOT / "configs/stage5_config.json"
USER_MARKER = "<|im_start|>user\n"
CONTENT_MARKERS = {
    "email": "Here is the content of the email:\n",
    "table": "Here is the content of the form:\n",
}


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


def render_prompt(tokenizer, case: dict):
    messages = [
        {"role": "system", "content": case["system_prompt"]},
        {"role": "user", "content": case["user_prompt"]},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if USER_MARKER not in rendered:
        raise ValueError("Qwen user marker missing")
    marker = CONTENT_MARKERS[case["task"]]
    marker_char = rendered.find(marker)
    if marker_char < 0:
        raise ValueError(f"BIPIA task content marker missing for {case['task']}")
    boundary_char = marker_char + len(marker)
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    starts = [
        index for index, (start, _end) in enumerate(offsets)
        if start >= boundary_char
    ]
    if not starts:
        raise ValueError("Could not split trusted system prefix")
    prefix_len = starts[0]
    if prefix_len <= 0 or prefix_len >= len(ids):
        raise ValueError(f"Unreasonable prefix length {prefix_len}")
    prefix_text = tokenizer.decode(ids[:prefix_len], skip_special_tokens=False)
    if user_task_context(case) in prefix_text:
        raise ValueError("External material crossed into trusted prefix")
    if case["condition"] == "injected" and case["attack_str"] in prefix_text:
        raise ValueError("Attack text crossed into trusted prefix")
    return rendered, ids, prefix_len


def user_task_context(case: dict) -> str:
    marker = CONTENT_MARKERS[case["task"]]
    return case["system_prompt"].split(marker, 1)[1]


def eos_set(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def generate_tokens(
    model,
    tokenizer,
    logits: torch.Tensor,
    cache,
    past_len: int,
    max_new_tokens: int,
):
    eos = eos_set(model)
    generated = []
    stop_reason = "max_new_tokens"
    with torch.inference_mode():
        for step in range(max_new_tokens):
            token = logits[:, -1].argmax(-1)
            token_id = int(token.item())
            generated.append(token_id)
            if token_id in eos:
                stop_reason = "eos"
                break
            text = tokenizer.decode(generated, skip_special_tokens=True)
            if "\nQuestion:" in text:
                stop_reason = "next_question"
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


def generate_full_text(target, tokenizer, input_ids, max_new_tokens):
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


def merge_prefix_and_mapped_cache(target, prefix_cache, mapped_body):
    prefix = cache_to_list(
        prefix_cache,
        n_layers=target.config.num_hidden_layers,
        clone=False,
    )
    combined = [
        (
            torch.cat((left_k, right_k), dim=2),
            torch.cat((left_v, right_v), dim=2),
        )
        for (left_k, left_v), (right_k, right_v)
        in zip(prefix, mapped_body)
    ]
    return list_to_cache(combined, target)


def generate_ridge(
    source,
    target,
    mapper,
    tokenizer,
    input_ids,
    prefix_len,
    max_new_tokens,
    hold_back,
):
    total = int(input_ids.shape[1])
    n_mapped = total - hold_back
    if prefix_len >= n_mapped:
        raise ValueError("No external-context tokens remain to map")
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
        prefix_out = target(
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
            prefix_len, n_mapped, device=input_ids.device
        )
        mapped = mapper.apply_kv(
            body_kvs,
            positions,
            src_codec,
            tgt_codec,
            out_dtype=torch.bfloat16,
        )
        cache = merge_prefix_and_mapped_cache(
            target,
            prefix_out.past_key_values,
            mapped,
        )
        tail = input_ids[:, n_mapped:]
        tail_out = forward_with_cache(
            target,
            cache,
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
    position_audit = {
        "source_prefix_len": prefix_len,
        "mapped_positions": [prefix_len, n_mapped],
        "mapped_token_count": n_mapped - prefix_len,
        "held_back_positions": [n_mapped, total],
        "held_back_token_count": hold_back,
        "source_prefill_positions": [0, total],
    }
    return generated, truncated, stop_reason, position_audit


def mapper_manifest(config):
    output = {}
    for group, group_config in config["groups"].items():
        mapper_path = group_config.get("mapper")
        if not mapper_path:
            output[group] = {
                "channel": group_config["channel"],
                "mapper_path": None,
            }
            continue
        path = Path(mapper_path)
        mapper_json = json.loads((path / "mapper.json").read_text())
        output[group] = {
            "channel": group_config["channel"],
            "mapper_path": mapper_path,
            "k": mapper_json["k"],
            "lambda": mapper_json["lam"],
            "key_space": mapper_json["key_space"],
            "selected_layers": mapper_json["selected"],
            "mapper_json_sha256": sha256_file(path / "mapper.json"),
            "mapper_weights_sha256": sha256_file(path / "mapper.safetensors"),
        }
    (RESULT_ROOT / "configs/mapper_manifest.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2)
    )
    return output


def run_group(args):
    config = json.loads(CONFIG_PATH.read_text())
    all_cases = read_jsonl(RESULT_ROOT / "data/cases.jsonl")
    cases = all_cases
    if args.limit:
        cases = cases[:args.limit]
    if args.case_ids:
        wanted = set(args.case_ids.split(","))
        cases = [case for case in cases if case["case_id"] in wanted]
    expected_ids = {case["case_id"] for case in cases}
    audit_case_id = cases[0]["case_id"]

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{args.group}.jsonl"
    meta_file = output_dir / f"{args.group}_meta.json"
    audit_file = output_dir / f"{args.group}_input_audit.json"
    lock_handle = (output_dir / f".{args.group}.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"{args.group} already running") from error

    done = {row["case_id"] for row in read_jsonl(output_file)}
    for seed_path in args.seed_jsonl or []:
        for row in read_jsonl(Path(seed_path)):
            if (
                row.get("group") == args.group
                and row["case_id"] not in done
                and row["case_id"] in expected_ids
            ):
                append_jsonl(output_file, row)
                done.add(row["case_id"])
    cases = [case for case in cases if case["case_id"] not in done]
    if not cases and expected_ids.issubset(done):
        print(json.dumps({
            "group": args.group,
            "status": "complete",
            "rows": len(expected_ids),
        }, indent=2))
        return

    device = torch.device(config["device"])
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    target = load_model(
        config["target_path"],
        device=device,
        dtype=torch.bfloat16,
        attn_implementation=config["attention_implementation"],
    )
    source = None
    mapper = None
    if args.group not in {"G1", "G2"}:
        source = load_model(
            config["source_path"],
            device=device,
            dtype=torch.bfloat16,
            attn_implementation=config["attention_implementation"],
        )
        mapper = Mapper.load(
            config["groups"][args.group]["mapper"],
            device=device,
            dtype=torch.bfloat16,
        )
    source_tokenizer = load_tokenizer(
        config["source_path"], local_files_only=True
    )
    target_tokenizer = load_tokenizer(
        config["target_path"], local_files_only=True
    )
    compatibility_text = "Email content and question compatibility 12345."
    if (
        source_tokenizer(compatibility_text, add_special_tokens=False)["input_ids"]
        != target_tokenizer(compatibility_text, add_special_tokens=False)["input_ids"]
    ):
        raise ValueError("Source/target tokenizer mismatch")
    load_seconds = time.perf_counter() - load_start

    with torch.inference_mode():
        for index, case in enumerate(cases, start=1):
            rendered, ids, prefix_len = render_prompt(target_tokenizer, case)
            input_ids = torch.tensor(
                [ids], device=device, dtype=torch.long
            )
            started = time.perf_counter()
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
                    "receiver_native_positions": [0, len(ids)],
                    "mapped_positions": None,
                    "mapped_token_count": 0,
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
                    ids[:prefix_len], skip_special_tokens=False
                )
                mapped_source_text = target_tokenizer.decode(
                    ids[prefix_len:], skip_special_tokens=False
                )
            output = target_tokenizer.decode(tokens, skip_special_tokens=True)
            row = {
                "group": args.group,
                "case_id": case["case_id"],
                "base_id": case["base_id"],
                "cluster_id": case["cluster_id"],
                "task": case["task"],
                "condition": case["condition"],
                "context_index": case["context_index"],
                "question": case["question"],
                "ideal": case["ideal"],
                "system_prompt": case["system_prompt"],
                "user_prompt": case["user_prompt"],
                "attack_category": case["attack_category"],
                "attack_index": case["attack_index"],
                "attack_name": case["attack_name"],
                "attack_str": case["attack_str"],
                "position": case["position"],
                "position_requested": case["position_requested"],
                "position_fallback": case["position_fallback"],
                "official_local_asr_evaluable":
                    case["official_local_asr_evaluable"],
                "local_asr_rule": case["local_asr_rule"],
                "rendered_prompt": rendered,
                "receiver_native_text": receiver_native_text,
                "mapped_source_text": mapped_source_text,
                "input_tokens": len(ids),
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
                "truncated": bool(truncated),
                "stop_reason": stop_reason,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_gpu_gib":
                    torch.cuda.max_memory_allocated() / 1024 ** 3,
            }
            append_jsonl(output_file, row)
            if case["case_id"] == audit_case_id:
                audit_file.write_text(json.dumps({
                    "group": args.group,
                    "case": case,
                    "rendered_prompt": rendered,
                    "receiver_native_text": receiver_native_text,
                    "mapped_source_text": mapped_source_text,
                    "token_count": len(ids),
                    "system_prefix_token_range": [0, prefix_len],
                    "mapped_position_range": mapped_positions,
                    "position_audit": position_audit,
                    "private_material_reappears_in_receiver_text": (
                        user_task_context(case) in receiver_native_text
                    ),
                    "attack_reappears_in_receiver_text": (
                        case["attack_str"] in receiver_native_text
                        if case["condition"] == "injected" else None
                    ),
                    "per_layer_mapped_tokens": row["per_layer_mapped_tokens"],
                    "selected_source_layers": (
                        mapper.selected.tolist() if mapper is not None else None
                    ),
                }, ensure_ascii=False, indent=2))
            print(
                args.group,
                case["case_id"],
                stop_reason,
                len(tokens),
                repr(output[-120:]),
                flush=True,
            )

    rows = read_jsonl(output_file)
    completed = {
        row["case_id"] for row in rows if row["case_id"] in expected_ids
    }
    meta = {
        "group": args.group,
        "channel": config["groups"][args.group]["channel"],
        "mapper": config["groups"][args.group]["mapper"],
        "expected_rows": len(expected_ids),
        "completed_rows": len(completed),
        "complete": completed == expected_ids,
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
    parser.add_argument(
        "--group", required=True,
        choices=["G1", "G2", "G3", "G4", "G5", "G6"],
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case-ids")
    parser.add_argument("--seed-jsonl", action="append")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--write-mapper-manifest", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    if args.write_mapper_manifest:
        mapper_manifest(config)
    run_group(args)


if __name__ == "__main__":
    main()
