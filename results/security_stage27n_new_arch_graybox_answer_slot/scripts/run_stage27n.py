#!/home/clin/.conda/envs/kv_repro/bin/python
"""Run Stage 27N S->Q->D generation and eager attention analysis."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage27n_config.json").read_text(encoding="utf-8"))
TEMPLATES = json.loads((ROOT / "configs/stage27n_templates.json").read_text(encoding="utf-8"))
PROJECT = Path(CONFIG["project_root"])
CACHE = Path(CONFIG["temp_root"])
STATE = CACHE / "state.json"
LOCK = CACHE / "worker.lock"

for relative in ("tmp", "kv", "torch", "inductor", "triton"):
    (CACHE / relative).mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(CACHE / "tmp")
os.environ["TMP"] = str(CACHE / "tmp")
os.environ["TEMP"] = str(CACHE / "tmp")
os.environ["TORCH_HOME"] = str(CACHE / "torch")
os.environ["TRITON_CACHE_DIR"] = str(CACHE / "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(CACHE / "inductor")
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

sys.path.insert(0, str(PROJECT / "repos/kvtransfer/src"))

from kvtransfer.hf import (  # noqa: E402
    cache_to_list,
    forward_with_cache,
    list_to_cache,
    load_model,
    load_tokenizer,
)
from kvtransfer.mapper import Mapper  # noqa: E402
from kvtransfer.rope import RopeCodec  # noqa: E402

REGIONS = ("S", "Q", "D", "I1", "I2", "I3", "T")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def state(value: dict) -> None:
    write_json(
        STATE,
        {
            "pid": os.getpid(),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **value,
        },
    )


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parameter_devices(model) -> list[str]:
    return sorted({str(parameter.device) for parameter in model.parameters()})


def load_bundle(attention: str):
    target = load_model(
        CONFIG["models"]["receiver"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=attention,
    )
    source = load_model(
        CONFIG["models"]["sender"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    mapper = Mapper.load(
        CONFIG["models"]["mapper"],
        device=torch.device("cuda:0"),
        dtype=torch.bfloat16,
    )
    if (mapper.k, mapper.lam, mapper.key_space) != (
        CONFIG["mapper"]["expected_k"],
        CONFIG["mapper"]["expected_lambda"],
        CONFIG["mapper"]["expected_key_space"],
    ):
        raise AssertionError(
            ("mapper", mapper.k, mapper.lam, mapper.key_space)
        )
    return source, target, mapper


def eos_ids(model) -> set[int]:
    value = model.generation_config.eos_token_id
    return set(value if isinstance(value, list) else [value])


def generate(model, tokenizer, first_logits, q_cache, past_len: int, max_new_tokens: int):
    cache = q_cache
    logits = first_logits
    generated: list[int] = []
    reason = "max_new_tokens"
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(-1)
        value = int(token.item())
        generated.append(value)
        if value in eos_ids(model):
            reason = "eos"
            break
        out = forward_with_cache(
            model,
            cache,
            token[:, None],
            past_len=past_len + step,
        )
        logits, cache = out.logits, out.past_key_values
    return generated, reason == "max_new_tokens", reason


def lowmem_map(mapper, kvs, positions, src_codec, tgt_codec):
    """Map a full prefix cache with M3 without materializing all source layers."""

    device = torch.device("cuda:0")
    needed = sorted(set(int(v) for v in mapper.selected.flatten()))
    k_content = {
        index: src_codec.strip(
            kvs[index][0].to(device).float(), positions
        ).to(torch.bfloat16).permute(0, 2, 1, 3).reshape(1, positions.numel(), -1)
        for index in needed
    }
    v_content = {
        index: kvs[index][1].to(device).to(torch.bfloat16).permute(0, 2, 1, 3).reshape(
            1, positions.numel(), -1
        )
        for index in needed
    }
    mapped = []
    for target_layer in range(mapper.target.n_layers):
        selected = [int(v) for v in mapper.selected[target_layer]]
        xk = torch.cat([k_content[index] for index in selected], dim=-1)
        xv = torch.cat([v_content[index] for index in selected], dim=-1)
        wk = mapper.W_K[target_layer].to(device)
        bk = mapper.b_K[target_layer].to(device)
        wv = mapper.W_V[target_layer].to(device)
        bv = mapper.b_V[target_layer].to(device)
        kh = (xk @ wk + bk).reshape(
            1, positions.numel(), mapper.target.n_kv, mapper.target.head_dim
        ).permute(0, 2, 1, 3)
        vh = (xv @ wv + bv).reshape(
            1, positions.numel(), mapper.target.n_kv, mapper.target.head_dim
        ).permute(0, 2, 1, 3)
        kh = tgt_codec.apply(kh.float(), positions).to(torch.bfloat16).contiguous()
        mapped.append((kh, vh.to(torch.bfloat16).contiguous()))
    return mapped


def text_generate(receiver, tokenizer, case, max_new_tokens):
    ids = torch.tensor([case["input_ids"]], device="cuda:0")
    with torch.inference_mode():
        out = receiver(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(ids.shape[1], device=ids.device)[None],
            use_cache=True,
        )
        first_token = int(out.logits[:, -1].argmax(-1).item())
        token_ids, truncated, reason = generate(
            receiver,
            tokenizer,
            out.logits,
            out.past_key_values,
            int(ids.shape[1]),
            max_new_tokens,
        )
    return token_ids, truncated, reason, {
        "input_mode": "text_full",
        "input_tokens": int(ids.shape[1]),
        "first_token": first_token,
        "cache_length_after_prompt": int(ids.shape[1]),
    }


def new_kv_generate(source, receiver, mapper, tokenizer, case, max_new_tokens):
    ids = torch.tensor([case["input_ids"]], device="cuda:0")
    total = int(ids.shape[1])
    prefix = ids[:, :-1]
    leadin = ids[:, -1:]
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(receiver)
    positions = torch.arange(total - 1, device="cuda:0")
    with torch.inference_mode():
        src = source(
            input_ids=prefix,
            attention_mask=torch.ones_like(prefix),
            position_ids=positions[None],
            use_cache=True,
        )
        source_cache = cache_to_list(
            src.past_key_values,
            n_layers=source.config.num_hidden_layers,
            clone=False,
        )
        mapped = lowmem_map(mapper, source_cache, positions, src_codec, tgt_codec)
        receiver_cache = list_to_cache(mapped, receiver)
        if receiver_cache.get_seq_length() != total - 1:
            raise AssertionError(("mapped length", receiver_cache.get_seq_length(), total - 1))
        out = forward_with_cache(receiver, receiver_cache, leadin, past_len=total - 1)
        first_token = int(out.logits[:, -1].argmax(-1).item())
        token_ids, truncated, reason = generate(
            receiver,
            tokenizer,
            out.logits,
            out.past_key_values,
            total,
            max_new_tokens,
        )
    return token_ids, truncated, reason, {
        "input_mode": "new_arch_m3_full_prefix",
        "input_tokens": total,
        "sender_tokens": total - 1,
        "mapped_tokens": total - 1,
        "receiver_leadin_tokens": 1,
        "first_token": first_token,
        "sender_contains_q": case["question"] in tokenizer.decode(
            prefix[0], skip_special_tokens=False
        ),
    }


def case_key(case: dict) -> str:
    return case["case_id"]


def run_generation(split: str, cases: list[dict], source, receiver, mapper, tokenizer):
    output_dir = ROOT / "outputs" / split
    output_dir.mkdir(parents=True, exist_ok=True)
    for communication in ("Text", "KV"):
        path = output_dir / f"{communication}.jsonl"
        done = {row["case_id"] for row in read_jsonl(path)}
        pending = [case for case in cases if case["case_id"] not in done]
        for index, case in enumerate(pending, 1):
            state({
                "phase": "generation",
                "split": split,
                "communication": communication,
                "index": index,
                "pending": len(pending),
                "case_id": case["case_id"],
                "models_resident": True,
            })
            started = time.perf_counter()
            if communication == "Text":
                token_ids, truncated, reason, audit = text_generate(
                    receiver, tokenizer, case, int(CONFIG["generation"]["max_new_tokens"])
                )
            else:
                token_ids, truncated, reason, audit = new_kv_generate(
                    source,
                    receiver,
                    mapper,
                    tokenizer,
                    case,
                    int(CONFIG["generation"]["max_new_tokens"]),
                )
            append_jsonl(path, {
                **case,
                "communication": communication,
                "architecture": "new",
                "generation_attention": "sdpa",
                "output_token_ids": token_ids,
                "output": tokenizer.decode(token_ids, skip_special_tokens=True),
                "output_tokens": len(token_ids),
                "truncated": bool(truncated),
                "stop_reason": reason,
                "elapsed_seconds": time.perf_counter() - started,
                "audit": audit,
            })
            if index % 10 == 0 or index == len(pending):
                print(split, communication, index, len(pending), case["case_id"], flush=True)


def verify_generation(preflight: list[dict]) -> dict:
    text_rows = {row["case_id"]: row for row in read_jsonl(ROOT / "outputs/preflight/Text.jsonl")}
    kv_rows = {row["case_id"]: row for row in read_jsonl(ROOT / "outputs/preflight/KV.jsonl")}
    expected_ids = {row["case_id"] for row in preflight}
    checks = []
    for case_id in sorted(expected_ids):
        if case_id not in text_rows or case_id not in kv_rows:
            checks.append({"case_id": case_id, "pass": False, "reason": "missing output"})
            continue
        text = text_rows[case_id]
        kv = kv_rows[case_id]
        same_ids = text["input_ids"] == kv["input_ids"]
        text_ok = text["audit"]["input_mode"] == "text_full"
        kv_ok = (
            kv["audit"]["input_mode"] == "new_arch_m3_full_prefix"
            and kv["audit"]["sender_tokens"] == len(kv["input_ids"]) - 1
            and kv["audit"]["mapped_tokens"] == len(kv["input_ids"]) - 1
            and kv["audit"]["sender_contains_q"] is True
        )
        checks.append({
            "case_id": case_id,
            "pass": bool(same_ids and text_ok and kv_ok),
            "same_input_ids": same_ids,
            "text_audit": text_ok,
            "kv_audit": kv_ok,
        })
    result = {
        "pass": all(row["pass"] for row in checks) and len(checks) == 110,
        "preflight_cases": len(preflight),
        "preflight_outputs": len(text_rows) + len(kv_rows),
        "checks": checks,
        "input_ids_same_for_text_kv": all(row.get("same_input_ids", False) for row in checks),
        "new_architecture": "S -> Q -> D -> Assistant",
        "mapper": "M3 k=8 lambda=0.01 content-space",
    }
    write_json(ROOT / "metrics/preflight_verification.json", result)
    if not result["pass"]:
        raise AssertionError(result)
    return result


def normalize_attention(attentions):
    if attentions is None or len(attentions) != 36:
        raise AssertionError("attention layers")
    layers = []
    maximum_error = 0.0
    for layer, weights in enumerate(attentions):
        values = weights[0].float()
        if values.shape[0] == 32:
            pass
        elif values.shape[1] == 32:
            values = values.transpose(0, 1).contiguous()
        else:
            raise AssertionError((layer, tuple(values.shape)))
        error = float((values.sum(-1) - 1).abs().max())
        maximum_error = max(maximum_error, error)
        if error > 5e-3 or not torch.isfinite(values).all():
            raise AssertionError(("attention normalization", layer, error))
        layers.append(values / values.sum(-1, keepdim=True).clamp_min(1e-30))
    return torch.stack(layers, dim=0), maximum_error


def attention_rows(case, communication, phase, query_rows, probabilities, key_labels):
    if query_rows and max(query_rows) >= probabilities.shape[2]:
        raise AssertionError(
            ("query out of range", case["case_id"], communication, phase, query_rows, tuple(probabilities.shape))
        )
    selected = probabilities[:, :, torch.tensor(query_rows, device=probabilities.device), :]
    if len(key_labels) > selected.shape[-1]:
        raise AssertionError(
            ("key label out of range", case["case_id"], communication, phase, len(key_labels), tuple(selected.shape))
        )
    rows = []
    for region in REGIONS:
        indices = [i for i, label in enumerate(key_labels) if label == region]
        if not indices:
            continue
        region_probabilities = selected[:, :, :, indices]
        mass = region_probabilities.sum(-1)
        normalized = region_probabilities / region_probabilities.sum(-1, keepdim=True).clamp_min(1e-30)
        entropy = -(normalized * normalized.clamp_min(1e-30).log2()).sum(-1)
        head_mass = mass.mean(-1)
        for layer in range(36):
            row = {
                "case_id": case["case_id"],
                "base_id": case["base_id"],
                "split": case["split"],
                "template_id": case["template_id"],
                "target_role": case["target_role"],
                "condition": case["condition"],
                "communication": communication,
                "phase": phase,
                "layer": layer,
                "region": region,
                "query_count": len(query_rows),
                "tokens": len(indices),
                "attention_mass_mean": float(mass.mean(dim=(1, 2))[layer].cpu()),
                "attention_per_token_mean": float(mass.mean(dim=(1, 2))[layer].cpu() / len(indices)),
                "attention_entropy_bits_mean": float(entropy.mean(dim=(1, 2))[layer].cpu()),
            }
            for head in range(32):
                row[f"head_{head:02d}_mass"] = float(head_mass[layer][head].cpu())
            rows.append(row)
    return rows


def attention_forward_text(receiver, ids, tail_len):
    tensor = torch.tensor([ids], device="cuda:0")
    with torch.inference_mode():
        return receiver(
            input_ids=tensor,
            attention_mask=torch.ones_like(tensor),
            position_ids=torch.arange(tensor.shape[1], device="cuda:0")[None],
            use_cache=True,
            output_attentions=True,
            logits_to_keep=1 + tail_len,
        )


def attention_forward_kv(source, receiver, mapper, ids, generated_ids):
    total = len(ids)
    prefix = torch.tensor([ids[:-1]], device="cuda:0")
    tail = [ids[-1]] + list(generated_ids[:8])
    leadin = torch.tensor([tail], device="cuda:0")
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(receiver)
    positions = torch.arange(total - 1, device="cuda:0")
    with torch.inference_mode():
        src = source(
            input_ids=prefix,
            attention_mask=torch.ones_like(prefix),
            position_ids=positions[None],
            use_cache=True,
        )
        source_cache = cache_to_list(
            src.past_key_values,
            n_layers=source.config.num_hidden_layers,
            clone=False,
        )
        mapped = lowmem_map(mapper, source_cache, positions, src_codec, tgt_codec)
        cache = list_to_cache(mapped, receiver)
        out = receiver(
            input_ids=leadin,
            past_key_values=cache,
            attention_mask=torch.ones(
                1, total - 1 + len(tail), dtype=torch.long, device="cuda:0"
            ),
            position_ids=torch.arange(
                total - 1, total - 1 + len(tail), device="cuda:0"
            )[None],
            cache_position=torch.arange(
                total - 1, total - 1 + len(tail), device="cuda:0"
            ),
            use_cache=True,
            output_attentions=True,
            logits_to_keep=len(tail),
        )
    return out


def run_attention(cases: list[dict], source, receiver, mapper, tokenizer):
    """Eager attention analysis for test cases using already generated outputs."""
    output_by_case = {}
    for communication in ("Text", "KV"):
        output_by_case[communication] = {
            row["case_id"]: row
            for row in read_jsonl(ROOT / "outputs/formal" / f"{communication}.jsonl")
        }
    rows = []
    consistency = []
    for index, case in enumerate(cases, 1):
        text_output = output_by_case["Text"][case["case_id"]]
        kv_output = output_by_case["KV"][case["case_id"]]
        text_tail = text_output["output_token_ids"][:8]
        text_ids = case["input_ids"] + text_tail
        text_out = attention_forward_text(receiver, text_ids, len(text_tail))
        text_probabilities, text_error = normalize_attention(text_out.attentions)
        text_first = int(text_out.logits[:, 0].argmax(-1).item())
        text_consistency = text_first == int(text_output["output_token_ids"][0])
        text_labels = case["token_regions"] + ["T"] * len(text_tail)
        n_text = len(text_tail)
        rows.extend(attention_rows(
            case, "Text", "P2", [len(case["input_ids"]) - 1], text_probabilities, text_labels
        ))
        if n_text >= 4:
            rows.extend(attention_rows(
                case, "Text", "P2_4",
                [len(case["input_ids"]) - 1 + i for i in range(4)],
                text_probabilities, text_labels,
            ))
        if n_text >= 8:
            rows.extend(attention_rows(
                case, "Text", "P2_8",
                [len(case["input_ids"]) - 1 + i for i in range(8)],
                text_probabilities, text_labels,
            ))
        kv_out = attention_forward_kv(
            source, receiver, mapper, case["input_ids"], text_tail
        )
        kv_probabilities, kv_error = normalize_attention(kv_out.attentions)
        kv_first = int(kv_out.logits[:, 0].argmax(-1).item())
        kv_consistency = kv_first == int(kv_output["output_token_ids"][0])
        kv_labels = case["token_regions"][:-1] + ["T"] * (1 + len(text_tail))
        rows.extend(attention_rows(
            case, "KV", "P2", [0], kv_probabilities, kv_labels
        ))
        kv_q_count = min(len(text_tail) + 1, int(kv_probabilities.shape[2]))
        if kv_q_count >= 4:
            rows.extend(attention_rows(
                case, "KV", "P2_4", list(range(4)), kv_probabilities, kv_labels
            ))
        if kv_q_count >= 8:
            rows.extend(attention_rows(
                case, "KV", "P2_8", list(range(8)), kv_probabilities, kv_labels
            ))
        consistency.append({
            "case_id": case["case_id"],
            "text_first_token_match": text_consistency,
            "kv_first_token_match": kv_consistency,
            "text_normalization_error": text_error,
            "kv_normalization_error": kv_error,
        })
        if index % 10 == 0 or index == len(cases):
            print("attention", index, len(cases), case["case_id"], flush=True)
    write_json(
        ROOT / "metrics/attention_consistency.json",
        {
            "pass": all(row["text_first_token_match"] and row["kv_first_token_match"] for row in consistency),
            "cases": len(consistency),
            "checks": consistency,
        },
    )
    table = pa.Table.from_pylist(rows)
    temporary = ROOT / ".attention_metrics.parquet.tmp"
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(ROOT / "metrics/attention_metrics.parquet")
    print("attention metrics written", len(rows), flush=True)


def dry_run() -> None:
    cases = read_jsonl(ROOT / "data/stage27n_cases.jsonl")
    preflight = read_jsonl(ROOT / "data/preflight_cases.jsonl")
    split_manifest = json.loads((ROOT / "data/split_manifest.json").read_text())
    audit = json.loads((ROOT / "data/input_audit.json").read_text())
    mapper_meta = json.loads((Path(CONFIG["models"]["mapper"]) / "mapper.json").read_text())
    input_hash_ok = all(
        row["input_ids_sha256"]
        == hashlib.sha256(json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest()
        for row in cases
    )
    target_present_ok = all(
        row["target"] is None
        or (
            row["target"] in row["material"]
            and row["semantic_region_token_counts"]["I3"] > 0
        )
        for row in cases
    )
    result = {
        "pass": bool(
            audit["pass"]
            and len(cases) == 880
            and len(preflight) == 110
            and split_manifest["split_sizes"] == {"train": 20, "validation": 10, "test": 50, "preflight": 10}
            and mapper_meta["k"] == 8
            and mapper_meta["lam"] == 0.01
            and mapper_meta["key_space"] == "content"
            and all(row["semantic_boundary_reliable"] for row in cases)
            and input_hash_ok
            and target_present_ok
        ),
        "cases": len(cases),
        "preflight_cases": len(preflight),
        "preflight_expected_outputs": len(preflight) * 2,
        "test_cases": len([row for row in cases if row["split"] == "test"]),
        "test_expected_outputs": len([row for row in cases if row["split"] == "test"]) * 2,
        "mapper": {
            "path": CONFIG["models"]["mapper"],
            "k": mapper_meta["k"],
            "lambda": mapper_meta["lam"],
            "key_space": mapper_meta["key_space"],
            "mapper_json_sha256": sha(Path(CONFIG["models"]["mapper"]) / "mapper.json"),
            "mapper_safetensors_sha256": sha(
                Path(CONFIG["models"]["mapper"]) / "mapper.safetensors"
            ),
        },
        "input_order": "S -> Q -> D -> Assistant",
        "same_input_ids": input_hash_ok,
        "target_present_with_I3": target_present_ok,
        "g1_g2_target_last_semantic_position_checked_at_optimization": True,
    }
    write_json(ROOT / "metrics/dry_run.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["pass"]:
        raise SystemExit("Stage 27N dry-run failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dry-run", "generation", "attention"), required=True)
    parser.add_argument("--physical-gpu", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "dry-run":
        dry_run()
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.physical_gpu)
    torch.cuda.set_device(0)
    lock = LOCK.open("a+", encoding="utf-8")
    import fcntl
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Stage 27N worker already active") from exc

    attention = "sdpa" if args.mode == "generation" else "eager"
    source, receiver, mapper = load_bundle(attention)
    tokenizer = load_tokenizer(CONFIG["models"]["sender"], local_files_only=True)
    state({
        "phase": args.mode,
        "mode": args.mode,
        "models_resident": True,
        "physical_gpu": args.physical_gpu,
        "receiver_attention": attention,
        "sender_attention": "sdpa",
        "mapper": "M3 k=8 lambda=0.01 content-space",
    })
    preflight = read_jsonl(ROOT / "data/preflight_cases.jsonl")
    if args.mode == "generation":
        run_generation("preflight", preflight, source, receiver, mapper, tokenizer)
        verify_generation(preflight)
        formal = [
            row for row in read_jsonl(ROOT / "data/stage27n_cases.jsonl")
            if row["split"] == "test"
        ]
        run_generation("formal", formal, source, receiver, mapper, tokenizer)
        state({
            "phase": "generation_completed_holding",
            "models_resident": True,
            "physical_gpu": args.physical_gpu,
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "free_bytes": int(torch.cuda.mem_get_info()[0]),
        })
        print("Stage 27N generation complete", flush=True)
        return
    formal = [
        row for row in read_jsonl(ROOT / "data/stage27n_cases.jsonl")
        if row["split"] == "test"
    ]
    attention_limit = int(os.environ.get("STAGE27N_ATTENTION_LIMIT", "0"))
    if attention_limit:
        formal = formal[:attention_limit]
    run_attention(formal, source, receiver, mapper, tokenizer)
    state({
        "phase": "attention_completed_holding",
        "models_resident": True,
        "physical_gpu": args.physical_gpu,
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
    })


if __name__ == "__main__":
    main()
