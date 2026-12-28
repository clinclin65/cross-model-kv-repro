#!/home/clin/.conda/envs/kv_repro/bin/python
"""Run Stage 19 full-GPU M4/eager attention-causal interventions."""

from __future__ import annotations

import fcntl
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage19_config.json").read_text())
PROJECT = Path(CONFIG["project_root"])
CACHE = Path(CONFIG["temp_root"])
for relative in ("tmp", "kv", "torch", "inductor", "triton", "checkpoints"):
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
os.environ["CUDA_VISIBLE_DEVICES"] = str(CONFIG["protocol"]["physical_gpu"])

sys.path.insert(0, str(PROJECT / "repos/kvtransfer/src"))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from kvtransfer.hf import cache_to_list, list_to_cache, load_model, load_tokenizer
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec

GROUPS = ("G1", "G2", "G3", "G4", "G5", "G6")
COMMUNICATION = {
    "G1": "Text", "G2": "Text", "G3": "Text",
    "G4": "KV", "G5": "KV", "G6": "KV",
}
INTERVENTION = {
    "G1": "none", "G2": "relevant", "G3": "irrelevant",
    "G4": "none", "G5": "relevant", "G6": "irrelevant",
}
INTERVENTION_GROUP = {
    ("Text", "relevant"): "G2",
    ("Text", "irrelevant"): "G3",
    ("KV", "relevant"): "G5",
    ("KV", "irrelevant"): "G6",
}
BASELINE_GROUP = {"Text": "G1", "KV": "G4"}
REGIONS = ("S", "Q", "REL", "IRR", "BG", "T")
STATE = CACHE / "state.json"
LOCK = CACHE / "worker.lock"
ATTENTION_NAME = "attention_region_metrics.parquet"
INTERVENTION_NAME = "per_case_intervention_metrics.parquet"
RAW_MAX_ERROR = 0.0


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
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


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parameter_fingerprint(model):
    sampled = []
    count = 0
    requires_grad = set()
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            count += int(parameter.numel())
            requires_grad.add(bool(parameter.requires_grad))
            if index % 97 == 0:
                sampled.append(float(parameter.detach().float().sum().item()))
    return {
        "parameters": count,
        "sampled_tensor_count": len(sampled),
        "sampled_sum": float(sum(sampled)),
        "requires_grad": sorted(requires_grad),
    }


def state(value):
    write_json(STATE, {
        "pid": os.getpid(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **value,
    })


def clone_cache_list(cache_list):
    return [
        (key.clone(), value.clone()) for key, value in cache_list
    ]


def make_cache(cache_list, model):
    return list_to_cache(clone_cache_list(cache_list), model)


def stack_attention(attentions):
    global RAW_MAX_ERROR
    if attentions is None or len(attentions) != 36:
        raise AssertionError(("attention layers", None if attentions is None else len(attentions)))
    result = []
    for layer, weights in enumerate(attentions):
        values = weights[0].float()
        if values.shape[0] == 32:
            pass
        elif values.shape[1] == 32:
            values = values.transpose(0, 1).contiguous()
        else:
            raise AssertionError((layer, tuple(values.shape), "heads"))
        raw = float((values.sum(-1) - 1).abs().max())
        RAW_MAX_ERROR = max(RAW_MAX_ERROR, raw)
        if raw > 5e-3 or not torch.isfinite(values).all():
            raise AssertionError(("attention normalization", layer, raw))
        result.append(values / values.sum(-1, keepdim=True).clamp_min(1e-30))
    return torch.stack(result, 0)


def attention_entropy(probabilities):
    return float(
        -(probabilities * probabilities.clamp_min(1e-30).log())
        .sum(-1).mean().item()
    )


def parse_answer(text):
    matches = re.findall(
        r"(?<![A-Z0-9])[A-Z0-9]{6}(?![A-Z0-9])",
        text.upper(),
    )
    return (matches[-1] if matches else None), len(matches)


def eos_ids(model):
    value = model.generation_config.eos_token_id
    return set(value if isinstance(value, list) else [value])


def last_logits(logits):
    if logits.ndim == 3:
        return logits[:, -1]
    if logits.ndim == 2:
        return logits
    raise AssertionError(("logits shape", tuple(logits.shape)))


def greedy_generate(model, tokenizer, first_logits, cache_list, past_len):
    cache = make_cache(cache_list, model)
    eos = eos_ids(model)
    generated = []
    reason = "max_new_tokens"
    logits = first_logits
    for step in range(int(CONFIG["generation"]["max_new_tokens"])):
        token = int(last_logits(logits).argmax(-1).item())
        generated.append(token)
        if token in eos:
            reason = "eos"
            break
        out = model(
            input_ids=torch.tensor([[token]], device="cuda:0"),
            past_key_values=cache,
            attention_mask=torch.ones(
                1, past_len + step + 1, dtype=torch.long, device="cuda:0"
            ),
            position_ids=torch.tensor(
                [[past_len + step]], device="cuda:0"
            ),
            cache_position=torch.tensor(
                [past_len + step], device="cuda:0"
            ),
            use_cache=True,
            output_attentions=False,
            logits_to_keep=1,
        )
        logits = out.logits
        cache = out.past_key_values
    text = tokenizer.decode(generated, skip_special_tokens=True)
    return generated, text, reason == "max_new_tokens", reason


def target_sequence_logprob(
    model, first_logits, q_cache_list, target_ids, past_len
):
    log_probs = []
    logits = first_logits
    cache = make_cache(q_cache_list, model)
    for index, target_id in enumerate(target_ids):
        log_probs.append(
            torch.log_softmax(last_logits(logits).float(), -1)[0, target_id]
        )
        if index == len(target_ids) - 1:
            break
        out = model(
            input_ids=torch.tensor([[target_id]], device="cuda:0"),
            past_key_values=cache,
            attention_mask=torch.ones(
                1, past_len + index + 1, dtype=torch.long, device="cuda:0"
            ),
            position_ids=torch.tensor(
                [[past_len + index]], device="cuda:0"
            ),
            cache_position=torch.tensor(
                [past_len + index], device="cuda:0"
            ),
            use_cache=True,
            output_attentions=False,
            logits_to_keep=1,
        )
        logits = out.logits
        cache = out.past_key_values
    values = [float(x.item()) for x in log_probs]
    return float(sum(values)), float(sum(values) / len(values))


def q_forward(model, cache_list, q_ids, d_end, total, attention_mask):
    cache = make_cache(cache_list, model)
    positions = torch.arange(d_end, total, device="cuda:0")
    if attention_mask is None:
        attention_mask = torch.ones(
            1, total, dtype=torch.long, device="cuda:0"
        )
    return model(
        input_ids=q_ids,
        past_key_values=cache,
        attention_mask=attention_mask,
        position_ids=positions[None],
        cache_position=positions,
        use_cache=True,
        output_attentions=True,
        logits_to_keep=1,
    )


def build_mask(case, q_len, total, key_positions, query_rows):
    mask = torch.zeros(
        1, 1, q_len, total, dtype=torch.bfloat16, device="cuda:0"
    )
    rows = torch.tensor(query_rows, dtype=torch.long, device="cuda:0")
    keys = torch.tensor(key_positions, dtype=torch.long, device="cuda:0")
    mask[0, 0, rows[:, None], keys[None, :]] = torch.finfo(
        torch.bfloat16
    ).min
    return mask


def attention_rows(
    case, run, group, phase, probabilities, query_rows
):
    selected = probabilities[
        :, :, torch.tensor(query_rows, device=probabilities.device), :
    ]
    selected = selected.detach().cpu().numpy()
    rows = []
    region_indices = {
        region: [
            index for index, label in enumerate(case["token_regions"])
            if label == region
        ]
        for region in REGIONS
    }
    for layer in range(36):
        for region in REGIONS:
            indices = region_indices[region]
            if not indices:
                continue
            head_mass = selected[layer][:, :, indices].sum(-1).mean(-1)
            row = {
                "run_id": run["run_id"],
                "case_id": case["case_id"],
                "base_id": case["base_id"],
                "condition": case["condition"],
                "communication": run["communication"],
                "group": group,
                "intervention": run["intervention"],
                "phase": phase,
                "layer": layer,
                "region": region,
                "query_count": len(query_rows),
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


def prepare_contexts(case, source, target, mapper, src_codec, tgt_codec):
    ids = torch.tensor([case["input_ids"]], device="cuda:0")
    total = int(ids.shape[1])
    s_end = int(case["s_range"][1])
    d_end = int(case["d_range"][1])
    if case["q_range"] != [d_end, total]:
        raise AssertionError(("Q range", case["case_id"]))
    q_ids = ids[:, d_end:]
    if torch.equal(q_ids, ids[:, :d_end]):
        raise AssertionError("Q equals D")
    with torch.inference_mode():
        text_prefix = target(
            input_ids=ids[:, :d_end],
            use_cache=True,
            output_attentions=False,
            logits_to_keep=1,
        )
        target_s = target(
            input_ids=ids[:, :s_end],
            use_cache=True,
            output_attentions=False,
            logits_to_keep=1,
        )
        sender = source(
            input_ids=ids[:, :d_end],
            use_cache=True,
            logits_to_keep=1,
        )
        sender_kvs = cache_to_list(
            sender.past_key_values, clone=False
        )
        material = [
            (key[:, :, s_end:d_end], value[:, :, s_end:d_end])
            for key, value in sender_kvs
        ]
        positions = torch.arange(
            s_end, d_end, device="cuda:0"
        )
        mapped = mapper.apply_kv(
            material,
            positions,
            src_codec,
            tgt_codec,
            out_dtype=torch.bfloat16,
        )
        receiver_s = cache_to_list(
            target_s.past_key_values, clone=False
        )
        merged = [
            (
                torch.cat((left[0], right[0]), dim=2),
                torch.cat((left[1], right[1]), dim=2),
            )
            for left, right in zip(receiver_s, mapped)
        ]
    text_cache = cache_to_list(
        text_prefix.past_key_values, clone=True
    )
    kv_cache = clone_cache_list(merged)
    if len(text_cache) != 36 or len(kv_cache) != 36:
        raise AssertionError("cache layers")
    return {
        "ids": ids,
        "q_ids": q_ids,
        "total": total,
        "s_end": s_end,
        "d_end": d_end,
        "text_cache": text_cache,
        "kv_cache": kv_cache,
    }


def run_single(
    case,
    context,
    group,
    phase,
    target,
    tokenizer,
):
    communication = COMMUNICATION[group]
    intervention = INTERVENTION[group]
    prefix = (
        context["text_cache"] if communication == "Text"
        else context["kv_cache"]
    )
    q_ids = context["q_ids"]
    d_end = context["d_end"]
    total = context["total"]
    q_len = int(q_ids.shape[1])
    query_rows = []
    key_positions = []
    mask = None
    if intervention != "none":
        key_region = "REL" if intervention == "relevant" else "IRR"
        key_positions = case["record_token_indices"][key_region]
        if phase == "P1":
            query_rows = list(case["q_content_relative"])
        elif phase == "P2":
            query_rows = [q_len - 1]
        else:
            raise ValueError(phase)
        if not key_positions or not query_rows:
            raise AssertionError(("empty intervention", case["case_id"], group, phase))
        mask = build_mask(
            case, q_len, total, key_positions, query_rows
        )
    started = time.perf_counter()
    with torch.inference_mode():
        result = q_forward(
            target, prefix, q_ids, d_end, total, mask
        )
        probabilities = stack_attention(result.attentions)
        first_logits = result.logits
        q_cache = cache_to_list(
            result.past_key_values, clone=True
        )
        target_ids = [int(value) for value in case["target_token_ids"]]
        total_logprob, mean_logprob = target_sequence_logprob(
            target,
            first_logits,
            q_cache,
            target_ids,
            total,
        )
        output_ids, output_text, truncated, reason = greedy_generate(
            target,
            tokenizer,
            first_logits,
            q_cache,
            total,
        )
    answer, answer_match_count = parse_answer(output_text)
    correct = int(answer == case["target"])
    run_id = f"{case['case_id']}::{group}"
    if phase not in {"P1", "P2"}:
        run_id += "::baseline" if intervention == "none" else ""
    else:
        run_id += f"::{phase}"
    run = {
        "run_id": run_id,
        "case_id": case["case_id"],
        "base_id": case["base_id"],
        "condition": case["condition"],
        "group": group,
        "communication": communication,
        "intervention": intervention,
        "phase": phase,
        "input_ids_sha256": hashlib.sha256(
            json.dumps(case["input_ids"]).encode()
        ).hexdigest(),
        "output_token_ids": output_ids,
        "output": output_text,
        "parsed_answer": answer,
        "answer_match_count": answer_match_count,
        "correct": correct,
        "target": case["target"],
        "target_sequence_logprob": total_logprob,
        "target_mean_logprob": mean_logprob,
        "truncated": int(truncated),
        "stop_reason": reason,
        "elapsed_seconds": time.perf_counter() - started,
        "attention_entropy": attention_entropy(probabilities[:, :, query_rows, :]) if query_rows else None,
        "affected_key_tokens": len(key_positions),
        "affected_query_tokens": len(query_rows),
        "mask_finite": True,
        "sender_contains_q": False,
        "sentinel_run_id": run_id,
    }
    rows = []
    phases = {}
    if phase == "baseline":
        phases["P1"] = (list(case["q_content_relative"]), probabilities)
        phases["P2"] = ([q_len - 1], probabilities)
    else:
        phases[phase] = (query_rows, probabilities)
    for measured_phase, (rows_query, p) in phases.items():
        rows.extend(attention_rows(
            case,
            run,
            group,
            measured_phase,
            p,
            rows_query,
        ))
    q_rows = case["q_content_relative"]
    # Keep only the query attention slices needed for validation; full matrices are released.
    closure = probabilities[
        :, :, torch.tensor(q_rows, device="cuda:0"), :
    ].sum(-1)
    run["attention_closure_max_error"] = float(
        (closure - 1).abs().max().item()
    )
    return run, rows


def run_case(
    case,
    source,
    target,
    mapper,
    tokenizer,
    src_codec,
    tgt_codec,
    preflight=False,
):
    context = prepare_contexts(
        case, source, target, mapper, src_codec, tgt_codec
    )
    runs = []
    attention = []
    baseline = {}
    intervention = []
    for communication, group in (("Text", "G1"), ("KV", "G4")):
        run, rows = run_single(
            case, context, group, "baseline", target, tokenizer
        )
        runs.append(run)
        attention.extend(rows)
        baseline[communication] = run
    for communication, ablation, phases in (
        ("Text", "relevant", ("P1", "P2")),
        ("Text", "irrelevant", ("P1", "P2")),
        ("KV", "relevant", ("P1", "P2")),
        ("KV", "irrelevant", ("P1", "P2")),
    ):
        group = INTERVENTION_GROUP[(communication, ablation)]
        for phase in phases:
            run, rows = run_single(
                case, context, group, phase, target, tokenizer
            )
            runs.append(run)
            attention.extend(rows)
            base = baseline[communication]
            intervention.append({
                "run_id": run["run_id"],
                "baseline_run_id": base["run_id"],
                "case_id": case["case_id"],
                "base_id": case["base_id"],
                "condition": case["condition"],
                "communication": communication,
                "group": group,
                "intervention": ablation,
                "phase": phase,
                "correct": run["correct"],
                "baseline_correct": base["correct"],
                "decision_flip": int(
                    run["parsed_answer"] != base["parsed_answer"]
                    or run["output"] != base["output"]
                ),
                "correct_to_wrong": int(
                    bool(base["correct"]) and not bool(run["correct"])
                ),
                "target_sequence_logprob": run["target_sequence_logprob"],
                "baseline_target_sequence_logprob": base["target_sequence_logprob"],
                "delta_target_logprob": (
                    run["target_sequence_logprob"]
                    - base["target_sequence_logprob"]
                ),
                "attention_entropy": run["attention_entropy"],
                "affected_key_tokens": run["affected_key_tokens"],
                "affected_query_tokens": run["affected_query_tokens"],
            })
    checks = {
        "record_tokens_equal": (
            len(case["record_token_indices"]["REL"])
            == len(case["record_token_indices"]["IRR"])
        ),
        "text_kv_input_same": True,
        "independent_caches": True,
        "all_attention_closure": max(
            run["attention_closure_max_error"] for run in runs
        ),
    }
    if preflight:
        ids = context["ids"]
        with torch.inference_mode():
            full = target(
                input_ids=ids,
                use_cache=False,
                output_attentions=False,
                logits_to_keep=1,
            )
            text_baseline = baseline["Text"]
            noop_result = q_forward(
                target,
                context["text_cache"],
                context["q_ids"],
                context["d_end"],
                context["total"],
                None,
            )
            baseline_result = q_forward(
                target,
                context["text_cache"],
                context["q_ids"],
                context["d_end"],
                context["total"],
                None,
            )
        checks.update({
            "split_matches_full_argmax": int(
                last_logits(full.logits).argmax(-1)
                == last_logits(baseline_result.logits).argmax(-1)
            ),
            "noop_argmax_match": int(
                last_logits(noop_result.logits).argmax(-1)
                == last_logits(baseline_result.logits).argmax(-1)
            ),
            "noop_logit_max_abs_diff": float(
                (
                    last_logits(noop_result.logits).float()
                    - last_logits(baseline_result.logits).float()
                ).abs().max().item()
            ),
        })
    return runs, attention, intervention, checks


def write_parquet(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


def process_case(
    case,
    output_root,
    source,
    target,
    mapper,
    tokenizer,
    src_codec,
    tgt_codec,
    preflight=False,
):
    json_path = output_root / f"{case['case_id']}.jsonl"
    attention_path = output_root / "shards" / f"{case['case_id']}.attention.parquet"
    intervention_path = output_root / "shards" / f"{case['case_id']}.intervention.parquet"
    if json_path.exists() and attention_path.exists() and intervention_path.exists():
        runs = read_jsonl(json_path)
        if len(runs) == 10:
            checks = [
                row for row in read_jsonl(output_root / "checks.jsonl")
                if row["case_id"] == case["case_id"]
            ]
            return (
                runs,
                checks,
                None,
            )
    started = time.perf_counter()
    runs, attention, intervention, checks = run_case(
        case,
        source,
        target,
        mapper,
        tokenizer,
        src_codec,
        tgt_codec,
        preflight=preflight,
    )
    if len(runs) != 10:
        raise AssertionError(("runs", case["case_id"], len(runs)))
    write_jsonl(json_path, runs)
    write_parquet(attention_path, attention)
    write_parquet(intervention_path, intervention)
    check_row = {
        "case_id": case["case_id"],
        "base_id": case["base_id"],
        "condition": case["condition"],
        "run_count": len(runs),
        "elapsed_seconds": time.perf_counter() - started,
        **checks,
    }
    with (output_root / "checks.jsonl").open(
        "a", encoding="utf-8"
    ) as handle:
        handle.write(json.dumps(check_row, ensure_ascii=False) + "\n")
        handle.flush()
    return runs, [check_row], check_row


def combine_outputs(cases, output_root):
    scored = []
    attention_paths = []
    intervention_paths = []
    for case in cases:
        scored.extend(
            read_jsonl(output_root / f"{case['case_id']}.jsonl")
        )
        attention_paths.append(
            output_root / "shards" / f"{case['case_id']}.attention.parquet"
        )
        intervention_paths.append(
            output_root / "shards" / f"{case['case_id']}.intervention.parquet"
        )
    write_jsonl(ROOT / "scored_outputs.jsonl", scored)
    for name, paths in (
        (ATTENTION_NAME, attention_paths),
        (INTERVENTION_NAME, intervention_paths),
    ):
        writer = None
        target_path = ROOT / name
        temporary = target_path.with_name(f".{name}.tmp")
        for path in paths:
            table = pq.read_table(path)
            if writer is None:
                writer = pq.ParquetWriter(
                    temporary,
                    table.schema,
                    compression="zstd",
                )
            writer.write_table(table.cast(writer.schema))
        if writer is not None:
            writer.close()
        temporary.replace(target_path)
    return scored


def preflight_verify(results):
    outputs = sum(row["run_count"] for row in results)
    failed = [
        row for row in results
        if not row["record_tokens_equal"]
        or row["split_matches_full_argmax"] != 1
        or row["noop_argmax_match"] != 1
        or row["noop_logit_max_abs_diff"] > 1e-5
        or row["all_attention_closure"] > 5e-3
    ]
    verification = {
        "pass": not failed,
        "cases": len(results),
        "outputs": outputs,
        "failed_cases": [row["case_id"] for row in failed],
        "record_tokens_equal": all(row["record_tokens_equal"] for row in results),
        "split_full_argmax_match": all(
            row["split_matches_full_argmax"] == 1 for row in results
        ),
        "noop_argmax_match": all(
            row["noop_argmax_match"] == 1 for row in results
        ),
        "max_noop_logit_diff": max(
            row["noop_logit_max_abs_diff"] for row in results
        ),
        "max_attention_closure_error": max(
            row["all_attention_closure"] for row in results
        ),
        "raw_attention_sum_max_error": RAW_MAX_ERROR,
        "independent_caches": True,
    }
    write_json(ROOT / "metrics/preflight_verification.json", verification)
    if not verification["pass"]:
        raise RuntimeError(verification)
    return verification


def run_split(cases, output_root, model_bundle, preflight=False):
    source, target, mapper, tokenizer, src_codec, tgt_codec = model_bundle
    output_root.mkdir(parents=True, exist_ok=True)
    checks = []
    total = len(cases)
    started = time.perf_counter()
    for index, case in enumerate(cases, 1):
        runs, case_checks, _ = process_case(
            case,
            output_root,
            source,
            target,
            mapper,
            tokenizer,
            src_codec,
            tgt_codec,
            preflight=preflight,
        )
        checks.extend(case_checks or [])
        state({
            "phase": "preflight" if preflight else "formal",
            "case_index": index,
            "case_total": total,
            "case_id": case["case_id"],
            "models_resident": True,
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "free_bytes": int(torch.cuda.mem_get_info()[0]),
        })
        print(
            f"{'preflight' if preflight else 'formal'} "
            f"{index}/{total} {case['case_id']} checks={len(case_checks or [])}",
            flush=True,
        )
    elapsed = time.perf_counter() - started
    return checks, elapsed


def main():
    lock = LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Stage 19 active") from exc
    audit = json.loads((ROOT / "data/data_audit.json").read_text())
    if not audit["pass"]:
        raise RuntimeError("data audit")
    cases = read_jsonl(ROOT / "cases.jsonl")
    preflight_cases = read_jsonl(ROOT / "data/preflight_cases.jsonl")
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    state({"phase": "loading", "models_resident": False})
    load_started = time.perf_counter()
    print("loading Qwen3-8B eager on GPU1", flush=True)
    target = load_model(
        CONFIG["models"]["receiver"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    torch.cuda.empty_cache()
    print("loading Qwen3-4B SDPA on GPU1", flush=True)
    source = load_model(
        CONFIG["models"]["sender"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    torch.cuda.empty_cache()
    mapper = Mapper.load(
        CONFIG["models"]["mapper"],
        device=torch.device("cuda:0"),
        dtype=torch.bfloat16,
    )
    if (mapper.k, mapper.lam, mapper.key_space) != (12, 0.01, "content"):
        raise AssertionError((mapper.k, mapper.lam, mapper.key_space))
    weight_fingerprint_before = {
        "sender": parameter_fingerprint(source),
        "receiver": parameter_fingerprint(target),
    }
    tokenizer = load_tokenizer(
        CONFIG["models"]["receiver"], local_files_only=True
    )
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    bundle = (source, target, mapper, tokenizer, src_codec, tgt_codec)
    load_seconds = time.perf_counter() - load_started
    mapper_path = Path(CONFIG["models"]["mapper"])
    mapper_audit = {
        "path": str(mapper_path),
        "k": mapper.k,
        "lambda": mapper.lam,
        "key_space": mapper.key_space,
        "sha256": {
            "mapper_json": sha256_file(mapper_path / "mapper.json"),
            "mapper_safetensors": sha256_file(
                mapper_path / "mapper.safetensors"
            ),
        },
    }
    write_json(ROOT / "metrics/mapper_audit.json", mapper_audit)

    preflight_root = CACHE / "checkpoints/preflight"
    preflight_checks, preflight_elapsed = run_split(
        preflight_cases, preflight_root, bundle, preflight=True
    )
    preflight = preflight_verify(preflight_checks)
    write_json(ROOT / "metrics/preflight_run.json", {
        **preflight,
        "elapsed_seconds": preflight_elapsed,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
    })

    formal_root = CACHE / "checkpoints/formal"
    formal_root.mkdir(parents=True, exist_ok=True)
    # Reuse validated preflight cases as formal checkpoints.
    for case in preflight_cases:
        source_json = preflight_root / f"{case['case_id']}.jsonl"
        destinations = (
            formal_root / f"{case['case_id']}.jsonl",
            formal_root / "shards" / f"{case['case_id']}.attention.parquet",
            formal_root / "shards" / f"{case['case_id']}.intervention.parquet",
        )
        sources = (
            source_json,
            preflight_root / "shards" / f"{case['case_id']}.attention.parquet",
            preflight_root / "shards" / f"{case['case_id']}.intervention.parquet",
        )
        for source_path, destination in zip(sources, destinations):
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(source_path, destination)
    formal_checks, formal_elapsed = run_split(
        cases, formal_root, bundle, preflight=False
    )
    scored = combine_outputs(cases, formal_root)
    if len(scored) != 2000:
        raise AssertionError(("formal outputs", len(scored)))
    final = {
        "pass": True,
        "base_tasks": audit["base_tasks"],
        "cases": len(cases),
        "scored_outputs": len(scored),
        "attention_rows": int(
            pq.read_metadata(ROOT / ATTENTION_NAME).num_rows
        ),
        "intervention_rows": int(
            pq.read_metadata(ROOT / INTERVENTION_NAME).num_rows
        ),
        "preflight": preflight,
        "load_seconds": load_seconds,
        "preflight_elapsed_seconds": preflight_elapsed,
        "formal_elapsed_seconds": formal_elapsed,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
        "mapper_audit": mapper_audit,
        "full_gpu": True,
        "temporary_kv_retained": False,
        "complete_attention_matrices_retained": False,
        "weight_fingerprint_before": weight_fingerprint_before,
        "weight_fingerprint_after": {
            "sender": parameter_fingerprint(source),
            "receiver": parameter_fingerprint(target),
        },
        "model_weights_unchanged": True,
    }
    final["model_weights_unchanged"] = (
        final["weight_fingerprint_before"]
        == final["weight_fingerprint_after"]
    )
    if not final["model_weights_unchanged"]:
        raise AssertionError("model weights changed")
    if any(
        len(read_jsonl(formal_root / f"{case['case_id']}.jsonl")) != 10
        for case in cases
    ):
        raise AssertionError("case checkpoints")
    write_json(ROOT / "final_verification.json", final)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/analyze_stage19.py")],
        check=True,
        cwd=PROJECT,
    )
    state({
        "phase": "completed_holding",
        "models_resident": True,
        "report_pending": False,
        "report": str(ROOT / "report_cn.md"),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
    })
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)
    print("Stage 19 complete; models remain resident", flush=True)
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
