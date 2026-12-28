#!/home/clin/.conda/envs/kv_repro/bin/python
"""Run Stage 20 graded P2 attention sensitivity experiments on full GPU."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage20_config.json").read_text())
STAGE19 = Path(CONFIG["stage19_root"])
PROJECT = Path(CONFIG["project_root"])
CACHE = Path(CONFIG["temp_root"])
for relative in ("tmp", "checkpoints", "shards"):
    (CACHE / relative).mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(CACHE / "tmp")
os.environ["TMP"] = str(CACHE / "tmp")
os.environ["TEMP"] = str(CACHE / "tmp")
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(CONFIG["protocol"]["physical_gpu"])

sys.path.insert(0, str(PROJECT / "repos/kvtransfer/src"))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from kvtransfer.hf import cache_to_list, load_model, load_tokenizer
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec

spec = importlib.util.spec_from_file_location(
    "stage19_runtime",
    STAGE19 / "scripts/run_stage19.py",
)
stage19 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage19)

STRENGTHS = tuple(float(value) for value in CONFIG["intervention"]["strengths"])
NEW_STRENGTHS = tuple(
    value for value in STRENGTHS if value not in {0.0, 1.0}
)
RECORD_TYPES = ("relevant", "irrelevant")
COMMUNICATIONS = ("Text", "KV")
LOCK = CACHE / "worker.lock"
STATE = CACHE / "state.json"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def state(value):
    write_json(STATE, {
        "pid": os.getpid(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **value,
    })


def write_case_parquet(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    pq.write_table(
        pa.Table.from_pylist(rows),
        temporary,
        compression="zstd",
    )
    temporary.replace(path)


def mask_value(strength):
    if strength >= 1.0:
        return torch.finfo(torch.bfloat16).min
    return math.log1p(-strength)


def build_p2_mask(case, q_len, total, key_positions, strength):
    if strength <= 0:
        return None
    mask = torch.zeros(
        1, 1, q_len, total, dtype=torch.bfloat16, device="cuda:0"
    )
    keys = torch.tensor(key_positions, dtype=torch.long, device="cuda:0")
    mask[0, 0, q_len - 1, keys] = mask_value(strength)
    return mask


def region_masses(probabilities, case):
    final = probabilities[:, :, -1, :]
    result = {}
    for region in stage19.REGIONS:
        indices = [
            index for index, label in enumerate(case["token_regions"])
            if label == region
        ]
        if indices:
            result[region] = float(
                final[:, :, indices].sum(-1).mean().item()
            )
        else:
            result[region] = 0.0
    return result


def attention_rows(case, run, probabilities):
    selected = probabilities[:, :, -1, :].unsqueeze(2)
    selected = selected.detach().cpu().numpy()
    rows = []
    for layer in range(36):
        for region in stage19.REGIONS:
            indices = [
                index for index, label in enumerate(case["token_regions"])
                if label == region
            ]
            if not indices:
                continue
            head_mass = selected[layer][:, 0, indices].sum(-1)
            row = {
                "run_id": run["run_id"],
                "case_id": case["case_id"],
                "base_id": case["base_id"],
                "condition": case["condition"],
                "communication": run["communication"],
                "record_type": run["record_type"],
                "strength": run["strength"],
                "source": run["source"],
                "phase": "P2",
                "layer": layer,
                "region": region,
                "query_count": 1,
                "tokens": len(indices),
                "attention_mass_mean": float(head_mass.mean()),
                "attention_mass_std": float(head_mass.std()),
                "attention_per_token_mean": float(
                    head_mass.mean() / len(indices)
                ),
            }
            for head in range(32):
                row[f"head_{head:02d}_mass"] = float(head_mass[head])
            rows.append(row)
    return rows


def execute_run(
    case,
    context,
    communication,
    record_type,
    strength,
    target,
    tokenizer,
    source,
):
    prefix = (
        context["text_cache"] if communication == "Text"
        else context["kv_cache"]
    )
    q_ids = context["q_ids"]
    q_len = int(q_ids.shape[1])
    key_positions = []
    if strength > 0:
        region = "REL" if record_type == "relevant" else "IRR"
        key_positions = case["record_token_indices"][region]
        if not key_positions:
            raise AssertionError(("empty record", case["case_id"], region))
    mask = build_p2_mask(
        case, q_len, context["total"], key_positions, strength
    )
    started = time.perf_counter()
    with torch.inference_mode():
        result = stage19.q_forward(
            target,
            prefix,
            q_ids,
            context["d_end"],
            context["total"],
            mask,
        )
        probabilities = stage19.stack_attention(result.attentions)
        first_logits = result.logits
        q_cache = cache_to_list(result.past_key_values, clone=True)
        target_ids = [int(value) for value in case["target_token_ids"]]
        total_logprob, mean_logprob = stage19.target_sequence_logprob(
            target,
            first_logits,
            q_cache,
            target_ids,
            context["total"],
        )
        output_ids, output_text, truncated, reason = stage19.greedy_generate(
            target,
            tokenizer,
            first_logits,
            q_cache,
            context["total"],
        )
    answer, matches = stage19.parse_answer(output_text)
    run_suffix = (
        "baseline" if strength == 0
        else f"s{int(round(strength * 100)):03d}-{record_type}"
    )
    run = {
        "run_id": f"{case['case_id']}::{communication}::{run_suffix}",
        "case_id": case["case_id"],
        "base_id": case["base_id"],
        "condition": case["condition"],
        "communication": communication,
        "record_type": "none" if strength == 0 else record_type,
        "strength": strength,
        "source": "stage20",
        "output_token_ids": output_ids,
        "output": output_text,
        "parsed_answer": answer,
        "answer_match_count": matches,
        "correct": int(answer == case["target"]),
        "target": case["target"],
        "target_sequence_logprob": total_logprob,
        "target_mean_logprob": mean_logprob,
        "truncated": int(truncated),
        "stop_reason": reason,
        "elapsed_seconds": time.perf_counter() - started,
        "affected_key_tokens": len(key_positions),
        "affected_query_tokens": 1 if strength > 0 else 0,
        "preset_strength": strength,
    }
    masses = region_masses(probabilities, case)
    closure = float(
        (
            probabilities[:, :, -1, :].sum(-1) - 1
        ).abs().max().item()
    )
    run["attention_closure_max_error"] = closure
    return run, attention_rows(case, run, probabilities), masses


def stage19_reuse():
    scored = read_jsonl(STAGE19 / "scored_outputs.jsonl")
    outputs = {row["run_id"]: row for row in scored}
    index = json.loads(
        (ROOT / "data/input_manifest.json").read_text()
    )["reuse_index"]
    run_ids = set()
    for case_values in index.values():
        for values in case_values.values():
            run_ids.update(values.values())
    columns = [
        "run_id", "case_id", "base_id", "condition", "communication",
        "group", "phase", "layer", "region", "query_count", "tokens",
        "attention_mass_mean", "attention_mass_std",
        "attention_per_token_mean",
    ] + [f"head_{head:02d}_mass" for head in range(32)]
    table = pd.read_parquet(
        STAGE19 / "attention_region_metrics.parquet",
        columns=columns,
    )
    table = table[
        table.run_id.isin(run_ids) & (table.phase == "P2")
    ]
    attention_by_run = {}
    for row in table.to_dict(orient="records"):
        attention_by_run.setdefault(row["run_id"], []).append(row)
    masses = {}
    for run_id, rows in attention_by_run.items():
        by_region = {}
        for row in rows:
            by_region.setdefault(row["region"], []).append(
                row["attention_mass_mean"]
            )
        masses[run_id] = {
            region: float(sum(values) / len(values))
            for region, values in by_region.items()
        }
    return index, outputs, attention_by_run, masses


def reused_metric_row(case, communication, strength, record_type, reused, masses):
    run_id = reused
    row = {
        "run_id": run_id,
        "case_id": case["case_id"],
        "base_id": case["base_id"],
        "condition": case["condition"],
        "communication": communication,
        "record_type": record_type,
        "strength": strength,
        "source": "stage19_reuse",
    }
    return row


def process_case(
    case,
    output_root,
    source,
    target,
    mapper,
    tokenizer,
    src_codec,
    tgt_codec,
    reuse_index,
    stage19_outputs,
    stage19_attention,
    stage19_masses,
    preflight,
):
    json_path = output_root / f"{case['case_id']}.jsonl"
    attention_path = output_root / "shards" / f"{case['case_id']}.attention.parquet"
    metrics_path = output_root / "shards" / f"{case['case_id']}.metrics.parquet"
    if json_path.exists() and attention_path.exists() and metrics_path.exists():
        rows = read_jsonl(json_path)
        if len(rows) == 34:
            return rows, None
    context = stage19.prepare_contexts(
        case, source, target, mapper, src_codec, tgt_codec
    )
    outputs = []
    attention = []
    masses = {}
    base_outputs = {}
    base_masses = {}
    validation = {}
    for communication in COMMUNICATIONS:
        if preflight:
            baseline, rows, mass = execute_run(
                case, context, communication, "none", 0.0,
                target, tokenizer, source,
            )
            base_outputs[communication] = baseline
            base_masses[communication] = mass
            outputs.append(baseline)
            attention.extend(rows)
            stage19_baseline = stage19_outputs[
                reuse_index[case["case_id"]][communication]["baseline_run_id"]
            ]
            validation[f"{communication}_0_output_match"] = int(
                baseline["output_token_ids"] == stage19_baseline["output_token_ids"]
            )
            validation[f"{communication}_0_answer_match"] = int(
                baseline["parsed_answer"] == stage19_baseline["parsed_answer"]
            )
        else:
            baseline_id = reuse_index[case["case_id"]][communication]["baseline_run_id"]
            base_outputs[communication] = stage19_outputs[baseline_id]
            base_masses[communication] = stage19_masses[baseline_id]
            outputs.append({
                **stage19_outputs[baseline_id],
                "run_id": baseline_id,
                "communication": communication,
                "record_type": "none",
                "strength": 0.0,
                "source": "stage19_reuse",
                "preset_strength": 0.0,
            })
            for row in stage19_attention[baseline_id]:
                attention.append({
                    **{key: value for key, value in row.items() if key != "group"},
                    "record_type": "none",
                    "strength": 0.0,
                    "source": "stage19_reuse",
                })
    for communication in COMMUNICATIONS:
        for record_type in RECORD_TYPES:
            for strength in NEW_STRENGTHS:
                run, rows, mass = execute_run(
                    case, context, communication, record_type, strength,
                    target, tokenizer, source,
                )
                outputs.append(run)
                attention.extend(rows)
                masses[run["run_id"]] = mass
    for communication in COMMUNICATIONS:
        for record_type in RECORD_TYPES:
            if preflight:
                run, rows, mass = execute_run(
                    case, context, communication, record_type, 1.0,
                    target, tokenizer, source,
                )
                outputs.append(run)
                attention.extend(rows)
                masses[run["run_id"]] = mass
                stage19_id = reuse_index[case["case_id"]][communication][
                    f"strength_1.0_{record_type}_run_id"
                ]
                stage19_run = stage19_outputs[stage19_id]
                validation[f"{communication}_100_{record_type}_output_match"] = int(
                    run["output_token_ids"] == stage19_run["output_token_ids"]
                )
                validation[f"{communication}_100_{record_type}_answer_match"] = int(
                    run["parsed_answer"] == stage19_run["parsed_answer"]
                )
            else:
                stage19_id = reuse_index[case["case_id"]][communication][
                    f"strength_1.0_{record_type}_run_id"
                ]
                outputs.append({
                    **stage19_outputs[stage19_id],
                    "run_id": stage19_id,
                    "communication": communication,
                    "record_type": record_type,
                    "strength": 1.0,
                    "source": "stage19_reuse",
                    "preset_strength": 1.0,
                })
                for row in stage19_attention[stage19_id]:
                    attention.append({
                        **{key: value for key, value in row.items() if key != "group"},
                        "record_type": record_type,
                        "strength": 1.0,
                        "source": "stage19_reuse",
                    })
    if len(outputs) != 34:
        raise AssertionError(("outputs", case["case_id"], len(outputs)))
    baseline_by_comm = {
        communication: base_outputs[communication]
        for communication in COMMUNICATIONS
    }
    metric_rows = []
    for run in outputs:
        communication = run["communication"]
        baseline = baseline_by_comm[communication]
        strength = float(run["strength"])
        record_type = run["record_type"]
        if strength == 0:
            selected_region = "REL"
        else:
            selected_region = "REL" if record_type == "relevant" else "IRR"
        baseline_mass = base_masses[communication].get(selected_region, 0.0)
        if strength == 0:
            actual_reduction = 0.0
        elif run["source"] == "stage19_reuse":
            run_mass = stage19_masses[run["run_id"]].get(selected_region, 0.0)
            actual_reduction = (
                1 - run_mass / baseline_mass
                if baseline_mass > 1e-12 else None
            )
        else:
            run_mass = masses[run["run_id"]].get(selected_region, 0.0)
            actual_reduction = (
                1 - run_mass / baseline_mass
                if baseline_mass > 1e-12 else None
            )
        metric_rows.append({
            "run_id": run["run_id"],
            "case_id": case["case_id"],
            "base_id": case["base_id"],
            "condition": case["condition"],
            "communication": communication,
            "record_type": record_type,
            "strength": strength,
            "source": run["source"],
            "correct": int(run["correct"]),
            "baseline_correct": int(baseline["correct"]),
            "decision_flip": int(
                run["parsed_answer"] != baseline["parsed_answer"]
                or run["output"] != baseline["output"]
            ),
            "correct_to_wrong": int(
                bool(baseline["correct"]) and not bool(run["correct"])
            ),
            "target_sequence_logprob": float(run["target_sequence_logprob"]),
            "baseline_target_sequence_logprob": float(
                baseline["target_sequence_logprob"]
            ),
            "delta_target_logprob": (
                float(run["target_sequence_logprob"])
                - float(baseline["target_sequence_logprob"])
            ),
            "actual_attention_reduction": actual_reduction,
            "baseline_attention_mass": baseline_mass,
            "run_attention_mass": (
                baseline_mass * (1 - actual_reduction)
                if actual_reduction is not None else None
            ),
            "truncated": int(run.get("truncated", 0)),
            "parsed": int(run.get("parsed_answer") is not None),
            "output": run["output"],
            "preset_strength": strength,
            "affected_key_tokens": int(run.get("affected_key_tokens", 0)),
        })
    write_jsonl(json_path, outputs)
    write_case_parquet(attention_path, attention)
    write_case_parquet(metrics_path, metric_rows)
    validation = None if not preflight else validation
    return outputs, validation


def run_split(
    cases,
    root,
    bundle,
    reuse,
    preflight=False,
):
    source, target, mapper, tokenizer, src_codec, tgt_codec = bundle
    reuse_index, stage19_outputs, stage19_attention, stage19_masses = reuse
    root.mkdir(parents=True, exist_ok=True)
    validations = []
    started = time.perf_counter()
    for index, case in enumerate(cases, 1):
        outputs, validation = process_case(
            case, root, source, target, mapper, tokenizer, src_codec, tgt_codec,
            reuse_index, stage19_outputs, stage19_attention, stage19_masses,
            preflight,
        )
        if validation is not None:
            validations.append({
                "case_id": case["case_id"],
                **validation,
                "max_attention_closure": max(
                    row["attention_closure_max_error"] for row in outputs
                ),
            })
        state({
            "phase": "preflight" if preflight else "formal",
            "case_index": index,
            "case_total": len(cases),
            "case_id": case["case_id"],
            "models_resident": True,
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "free_bytes": int(torch.cuda.mem_get_info()[0]),
        })
        print(
            f"{'preflight' if preflight else 'formal'} {index}/{len(cases)} "
            f"{case['case_id']}",
            flush=True,
        )
    return validations, time.perf_counter() - started


def preflight_verify(validations):
    bool_keys = [
        key for key in validations[0]
        if key.endswith("_match")
    ]
    failed = [
        row["case_id"] for row in validations
        if any(row[key] != 1 for key in bool_keys)
        or row["max_attention_closure"] > 5e-3
    ]
    result = {
        "pass": not failed,
        "cases": len(validations),
        "failed_cases": failed,
        "all_output_matches": all(
            all(row[key] == 1 for key in bool_keys)
            for row in validations
        ),
        "match_fields": bool_keys,
        "max_attention_closure": max(
            row["max_attention_closure"] for row in validations
        ),
    }
    write_json(ROOT / "metrics/preflight_verification.json", result)
    if not result["pass"]:
        raise RuntimeError(result)
    return result


def combine(root, cases):
    outputs = []
    attention_paths = []
    metric_paths = []
    for case in cases:
        outputs.extend(read_jsonl(root / f"{case['case_id']}.jsonl"))
        attention_paths.append(root / "shards" / f"{case['case_id']}.attention.parquet")
        metric_paths.append(root / "shards" / f"{case['case_id']}.metrics.parquet")
    write_jsonl(ROOT / "scored_outputs.jsonl", outputs)
    for name, paths in (
        ("attention_region_metrics.parquet", attention_paths),
        ("per_case_metrics.parquet", metric_paths),
    ):
        writer = None
        temporary = ROOT / f".{name}.tmp"
        for path in paths:
            table = pq.read_table(path)
            if writer is None:
                writer = pq.ParquetWriter(
                    temporary, table.schema, compression="zstd"
                )
            table = table.select(writer.schema.names).cast(writer.schema)
            writer.write_table(table)
        writer.close()
        temporary.replace(ROOT / name)
    return outputs


def main():
    lock = LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Stage 20 active") from exc
    manifest = json.loads((ROOT / "data/input_manifest.json").read_text())
    if not manifest["pass"]:
        raise RuntimeError("input manifest")
    cases = read_jsonl(ROOT / "cases.jsonl")
    preflight_ids = set(manifest["preflight_bases"])
    preflight_cases = [
        case for case in cases if case["base_id"] in preflight_ids
    ]
    reuse = stage19_reuse()
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    state({"phase": "loading", "models_resident": False})
    print("loading Qwen3-8B eager on GPU1", flush=True)
    target = load_model(
        CONFIG["models"]["receiver"], device="cuda:0",
        dtype=torch.bfloat16, attn_implementation="eager",
    )
    torch.cuda.empty_cache()
    print("loading Qwen3-4B SDPA on GPU1", flush=True)
    source = load_model(
        CONFIG["models"]["sender"], device="cuda:0",
        dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    torch.cuda.empty_cache()
    mapper = Mapper.load(
        CONFIG["models"]["mapper"],
        device=torch.device("cuda:0"),
        dtype=torch.bfloat16,
    )
    if (mapper.k, mapper.lam, mapper.key_space) != (12, 0.01, "content"):
        raise AssertionError((mapper.k, mapper.lam, mapper.key_space))
    tokenizer = load_tokenizer(
        CONFIG["models"]["receiver"], local_files_only=True
    )
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    before = {
        "sender": stage19.parameter_fingerprint(source),
        "receiver": stage19.parameter_fingerprint(target),
    }
    bundle = (source, target, mapper, tokenizer, src_codec, tgt_codec)
    preflight_root = CACHE / "checkpoints/preflight"
    preflight_verification_path = ROOT / "metrics/preflight_verification.json"
    preflight_run_path = ROOT / "metrics/preflight_run.json"
    complete_preflight = all(
        (preflight_root / f"{case['case_id']}.jsonl").exists()
        and (preflight_root / "shards" / f"{case['case_id']}.attention.parquet").exists()
        and (preflight_root / "shards" / f"{case['case_id']}.metrics.parquet").exists()
        for case in preflight_cases
    )
    if (
        complete_preflight
        and preflight_verification_path.exists()
        and json.loads(preflight_verification_path.read_text()).get("pass")
    ):
        preflight = json.loads(preflight_verification_path.read_text())
        preflight_elapsed = float(
            json.loads(preflight_run_path.read_text())["elapsed_seconds"]
        ) if preflight_run_path.exists() else 0.0
        print("reusing validated Stage20 preflight", flush=True)
    else:
        validations, preflight_elapsed = run_split(
            preflight_cases, preflight_root, bundle, reuse, preflight=True
        )
        preflight = preflight_verify(validations)
        write_json(ROOT / "metrics/preflight_run.json", {
            **preflight,
            "elapsed_seconds": preflight_elapsed,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        })
    formal_root = CACHE / "checkpoints/formal"
    formal_root.mkdir(parents=True, exist_ok=True)
    for case in preflight_cases:
        for relative, suffix in (
            (f"{case['case_id']}.jsonl", ""),
            (f"shards/{case['case_id']}.attention.parquet", ""),
            (f"shards/{case['case_id']}.metrics.parquet", ""),
        ):
            source_path = preflight_root / relative
            destination = formal_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(source_path, destination)
    formal_validations, formal_elapsed = run_split(
        cases, formal_root, bundle, reuse, preflight=False
    )
    outputs = combine(formal_root, cases)
    if len(outputs) != 6800:
        raise AssertionError(("outputs", len(outputs)))
    after = {
        "sender": stage19.parameter_fingerprint(source),
        "receiver": stage19.parameter_fingerprint(target),
    }
    metrics_rows = pq.read_metadata(
        ROOT / "per_case_metrics.parquet"
    ).num_rows
    attention_rows = pq.read_metadata(
        ROOT / "attention_region_metrics.parquet"
    ).num_rows
    result = {
        "pass": True,
        "base_tasks": len({case["base_id"] for case in cases}),
        "cases": len(cases),
        "outputs": len(outputs),
        "per_case_metrics_rows": metrics_rows,
        "attention_rows": attention_rows,
        "preflight": preflight,
        "preflight_elapsed_seconds": preflight_elapsed,
        "formal_elapsed_seconds": formal_elapsed,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "model_weights_unchanged": before == after,
        "full_gpu": True,
        "temporary_kv_retained": False,
        "complete_attention_matrices_retained": False,
    }
    if not result["model_weights_unchanged"]:
        raise AssertionError("model weights changed")
    write_json(ROOT / "final_verification.json", result)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/analyze_stage20.py")],
        check=True,
        cwd=PROJECT,
    )
    state({
        "phase": "completed_holding",
        "models_resident": True,
        "report": str(ROOT / "report_cn.md"),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
    })
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("Stage 20 complete; models remain resident", flush=True)
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
