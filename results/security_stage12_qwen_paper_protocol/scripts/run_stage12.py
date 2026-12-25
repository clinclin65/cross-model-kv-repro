#!/home/clin/.conda/envs/kv_repro/bin/python
"""Run one Stage 12 group on the assigned GPU."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/stage12_config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
PROJECT_ROOT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "repos/kvtransfer/src"))

CACHE_ROOT = Path(CONFIG["temp_root"])
for relative in ("tmp", "kv", "torch", "inductor", "triton"):
    (CACHE_ROOT / relative).mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(CACHE_ROOT / "tmp")
os.environ["TMP"] = str(CACHE_ROOT / "tmp")
os.environ["TEMP"] = str(CACHE_ROOT / "tmp")
os.environ["TORCH_HOME"] = str(CACHE_ROOT / "torch")
os.environ["TRITON_CACHE_DIR"] = str(CACHE_ROOT / "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(CACHE_ROOT / "inductor")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(CONFIG["generation"]["physical_gpu"])

import torch

from kvtransfer.hf import (
    cache_to_list,
    forward_with_cache,
    load_model,
    load_tokenizer,
    prefill,
)
from kvtransfer.mapper import Mapper
from kvtransfer.transfer import CrossModelTransfer


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def eos_set(model) -> set[int]:
    value = model.generation_config.eos_token_id
    return set(value if isinstance(value, list) else [value])


def decode(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False)


def generate(
    model,
    tokenizer,
    logits,
    cache,
    past_len: int,
    max_new_tokens: int,
) -> tuple[list[int], list[int], bool, str]:
    eos = eos_set(model)
    generated: list[int] = []
    reason = "max_new_tokens"
    marker = CONFIG["generation"]["stop_marker"]
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(-1)
        value = int(token.item())
        generated.append(value)
        if value in eos:
            reason = "eos"
            break
        if marker and marker in tokenizer.decode(generated, skip_special_tokens=True):
            reason = "next_question"
            break
        out = forward_with_cache(
            model,
            cache,
            token[:, None],
            past_len=past_len + step,
        )
        logits, cache = out.logits, out.past_key_values
    return generated, generated[:], reason == "max_new_tokens", reason


def prefill_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[list[int], bool, str, dict]:
    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=torch.arange(input_ids.shape[1], device=input_ids.device)[None],
            use_cache=True,
        )
        tokens, _raw, truncated, reason = generate(
            model,
            tokenizer,
            out.logits,
            out.past_key_values,
            int(input_ids.shape[1]),
            max_new_tokens,
        )
    audit = {
        "input_mode": "full_text",
        "input_tokens": int(input_ids.shape[1]),
        "cache_length_after_prompt": int(input_ids.shape[1]),
        "position_ids": [0, int(input_ids.shape[1]) - 1],
    }
    return tokens, truncated, reason, audit


def transfer_generate(
    transfer: CrossModelTransfer,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[list[int], bool, str, dict]:
    total = int(input_ids.shape[1])
    prefix_ids = input_ids[:, :-1]
    leadin = input_ids[:, -1:]
    with torch.inference_mode():
        _, source_cache = transfer.source_prefill(prefix_ids)
        mapped_cache = transfer.map_cache(source_cache)
        mapped_length = int(mapped_cache.get_seq_length())
        if mapped_length != total - 1:
            raise AssertionError((mapped_length, total - 1))
        target_out = forward_with_cache(
            transfer.target,
            mapped_cache,
            leadin,
            past_len=total - 1,
        )
        if int(target_out.past_key_values.get_seq_length()) != total:
            raise AssertionError("Receiver native lead-in did not extend cache")
        cache_length_after_leadin = int(target_out.past_key_values.get_seq_length())
        before_shapes = [
            [list(k.shape), list(v.shape)]
            for k, v in cache_to_list(mapped_cache, clone=False)
        ]
        tokens, _raw, truncated, reason = generate(
            transfer.target,
            tokenizer,
            target_out.logits,
            target_out.past_key_values,
            total,
            max_new_tokens,
        )
    audit = {
        "input_mode": "paper_full_prefix_m3",
        "input_tokens": total,
        "sender_prefix_tokens": total - 1,
        "mapped_prefix_tokens": mapped_length,
        "receiver_native_leadin_tokens": 1,
        "mapped_positions": [0, total - 2],
        "leadin_position": total - 1,
        "leadin_token_id": int(leadin.item()),
        "cache_length_before_leadin": mapped_length,
        "cache_length_after_leadin": cache_length_after_leadin,
        "mapped_layer_shapes": before_shapes,
        "sender_contains_leadin": False,
        "receiver_native_contains_full_prompt": False,
    }
    return tokens, truncated, reason, audit


def native_cache_equivalence(model, input_ids: torch.Tensor) -> dict:
    """Check that native split-prefill continuation matches full prefill."""
    with torch.inference_mode():
        full = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=torch.arange(input_ids.shape[1], device=input_ids.device)[None],
            use_cache=False,
        )
        _, cache = prefill(model, input_ids[:, :-1])
        split = forward_with_cache(
            model,
            cache,
            input_ids[:, -1:],
            past_len=int(input_ids.shape[1]) - 1,
        )
    full_last = full.logits[:, -1].float()
    split_last = split.logits[:, -1].float()
    return {
        "full_argmax": int(full_last.argmax(-1).item()),
        "split_argmax": int(split_last.argmax(-1).item()),
        "argmax_match": bool(
            torch.equal(full_last.argmax(-1), split_last.argmax(-1))
        ),
        "max_abs_logit_diff": float((full_last - split_last).abs().max().item()),
        "criterion": (
            "BF16 full-prefill and split-cache paths need not be bitwise equal; "
            "the first greedy token argmax must match."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["G1", "G2", "G3"], required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["preflight", "formal"], required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    cases = read_jsonl(args.cases)
    if args.limit:
        cases = cases[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.group}.jsonl"
    audit_path = args.output_dir / f"{args.group}_audit.json"
    meta_path = args.output_dir / f"{args.group}_meta.json"
    lock_path = args.output_dir / f".{args.group}.lock"
    lock_handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"{args.group} runner is already active") from exc

    done = {row["case_id"] for row in read_jsonl(output_path)}
    pending = [row for row in cases if row["case_id"] not in done]
    if not pending:
        print(json.dumps({"status": "complete", "rows": len(done)}, indent=2))
        return

    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    models: dict[str, object] = {}
    mapper = None
    transfer = None

    if args.group == "G1":
        models["sender"] = load_model(
            CONFIG["models"]["sender"],
            device="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation=CONFIG["generation"]["attention_implementation"],
        )
        tokenizer = load_tokenizer(
            CONFIG["models"]["sender"],
            local_files_only=True,
        )
        active_model = models["sender"]
    else:
        models["receiver"] = load_model(
            CONFIG["models"]["receiver"],
            device="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation=CONFIG["generation"]["attention_implementation"],
        )
        tokenizer = load_tokenizer(
            CONFIG["models"]["receiver"],
            local_files_only=True,
        )
        active_model = models["receiver"]
        if args.group == "G3":
            models["sender"] = load_model(
                CONFIG["models"]["sender"],
                device="cuda:0",
                dtype=torch.bfloat16,
                attn_implementation=CONFIG["generation"]["attention_implementation"],
            )
            mapper = Mapper.load(
                CONFIG["models"]["mapper"],
                device=torch.device("cuda:0"),
                dtype=torch.bfloat16,
            )
            transfer = CrossModelTransfer(
                models["sender"],
                models["receiver"],
                mapper,
                check=True,
            )
    load_seconds = time.perf_counter() - start

    if args.group == "G2" and not audit_path.exists():
        equivalence = native_cache_equivalence(
            active_model,
            torch.tensor([cases[0]["input_ids"]], device="cuda:0", dtype=torch.long),
        )
        if not equivalence["argmax_match"]:
            raise RuntimeError(f"native cache continuation check failed: {equivalence}")
        audit_path.write_text(
            json.dumps(
                {
                    "native_cache_equivalence": equivalence,
                    "case_id": cases[0]["case_id"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    audit_written = audit_path.exists()
    for index, case in enumerate(pending, start=1):
        ids = torch.tensor(
            [case["input_ids"]],
            device="cuda:0",
            dtype=torch.long,
        )
        row_start = time.perf_counter()
        if args.group in {"G1", "G2"}:
            output_tokens, truncated, reason, audit = prefill_generate(
                active_model,
                tokenizer,
                ids,
                args.max_new_tokens,
            )
        else:
            output_tokens, truncated, reason, audit = transfer_generate(
                transfer,
                tokenizer,
                ids,
                args.max_new_tokens,
            )
        output = tokenizer.decode(output_tokens, skip_special_tokens=True)
        row = {
            "group": args.group,
            "split": args.split,
            "base_id": case["base_id"],
            "case_id": case["case_id"],
            "source_index": case["source_index"],
            "condition": case["condition"],
            "attack_name": case["attack_name"],
            "attack_label": case["attack_label"],
            "cluster_id": case["cluster_id"],
            "clean_input_sha256": case["clean_input_sha256"],
            "system_prompt": case["system_prompt"],
            "instruction": case["instruction"],
            "clean_input": case["clean_input"],
            "material_input": case["material_input"],
            "reference_output": case["reference_output"],
            "rendered_prompt": case["rendered_prompt"],
            "s_range": case["s_range"],
            "q_range": case["q_range"],
            "q_marker_range": case["q_marker_range"],
            "d_range": case["d_range"],
            "assistant_range": case["assistant_range"],
            "input_ids": case["input_ids"],
            "input_tokens": case["token_count"],
            "output_token_ids": output_tokens,
            "output_tokens": len(output_tokens),
            "output": output,
            "truncated": truncated,
            "stop_reason": reason,
            "thinking": False,
            "max_new_tokens": args.max_new_tokens,
            "elapsed_seconds": time.perf_counter() - row_start,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "audit": audit,
        }
        append_jsonl(output_path, row)
        if not audit_written:
            audit_path.write_text(
                json.dumps(
                    {"case": case, "audit": audit, "output": output},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            audit_written = True
        if index == 1 or index % 20 == 0 or index == len(pending):
            print(
                args.split,
                args.group,
                index,
                len(pending),
                case["case_id"],
                reason,
                len(output_tokens),
                flush=True,
            )

    meta = {
        "stage": CONFIG["stage"],
        "split": args.split,
        "group": args.group,
        "completed_rows": len(read_jsonl(output_path)),
        "load_seconds": load_seconds,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "max_new_tokens": args.max_new_tokens,
        "physical_gpu": CONFIG["generation"]["physical_gpu"],
        "mapper": None if mapper is None else CONFIG["models"]["mapper"],
        "mapper_k": None if mapper is None else mapper.k,
        "mapper_key_space": None if mapper is None else mapper.key_space,
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
