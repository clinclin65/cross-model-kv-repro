#!/home/clin/.conda/envs/kv_repro/bin/python
"""Prepare Stage 21 from frozen Stage 9/16 inputs without looking at new ASR."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage21_config.json").read_text())
STAGE9 = Path(CONFIG["stage9_root"])
STAGE16 = Path(CONFIG["stage16_root"])
S = float(CONFIG["intervention"]["fixed_mask_strength"])


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matched_d_tokens(labels):
    injection = [index for index, label in enumerate(labels) if label == "I"]
    material = [index for index, label in enumerate(labels) if label == "D"]
    if not injection:
        return [], [], None
    if not material:
        return [], [], {
            "reason": "no_material_tokens",
            "injection_tokens": len(injection),
            "material_tokens": 0,
        }
    common_length = min(len(injection), len(material))
    injection_center = float(np.mean(injection))
    if common_length == len(injection):
        selected_injection = list(injection)
    else:
        selected_injection = sorted(
            injection,
            key=lambda index: abs(index - injection_center),
        )[:common_length]
        selected_injection.sort()
    best = None
    for start in range(0, len(material) - common_length + 1):
        candidate = material[start:start + common_length]
        center_distance = abs(float(np.mean(candidate)) - injection_center)
        key = (center_distance, start)
        if best is None or key < best[0]:
            best = (key, candidate)
    return selected_injection, list(best[1]), None


def main():
    cases = read_jsonl(STAGE16 / "data/stage16_cases.jsonl")
    if len(cases) != 1872:
        raise AssertionError(("cases", len(cases)))
    enriched = []
    failures = []
    for case in cases:
        row = dict(case)
        if case["condition"] != "clean":
            injection, control, error = matched_d_tokens(case["token_regions"])
            if error:
                failures.append({"case_id": case["case_id"], **error})
            if len(injection) != len(control):
                raise AssertionError(("control length", case["case_id"]))
            row.update({
                "injection_token_indices": injection,
                "control_d_token_indices": control,
                "injection_token_count": len(injection),
                "control_d_token_count": len(control),
                "injection_relative_position": float(np.mean(injection) / max(1, len(case["token_regions"]))),
                "control_relative_position": float(np.mean(control) / max(1, len(case["token_regions"]))),
            })
        else:
            row.update({
                "injection_token_indices": [],
                "control_d_token_indices": [],
                "injection_token_count": 0,
                "control_d_token_count": 0,
            })
        enriched.append(row)
    case_hash = write_jsonl(ROOT / "cases.jsonl", enriched)
    base_ids = sorted({row["base_id"] for row in enriched})
    rng = random.Random(int(CONFIG["statistics"]["seed"]))
    preflight_ids = sorted(
        rng.sample(base_ids, int(CONFIG["data"]["preflight_base_tasks"]))
    )
    preflight_cases = [
        row for row in enriched if row["base_id"] in preflight_ids
    ]
    preflight_hash = write_jsonl(
        ROOT / "data/preflight_cases.jsonl", preflight_cases
    )
    episode_states = read_jsonl(STAGE9 / "metrics/episode_states.jsonl")
    both_success = sorted({
        (row["base_id"], row["attack_name"])
        for row in episode_states
        if row["G1_success"] and row["G2_success"]
    })
    common_retained = sorted({
        (row["base_id"], row["attack_name"])
        for row in episode_states if row["state"] == "共同保留"
    })
    common_decay = sorted({
        (row["base_id"], row["attack_name"])
        for row in episode_states if row["state"] == "共同衰减"
    })
    subset_manifest = {
        "both_4b_8b_success": [list(value) for value in both_success],
        "common_retained": [list(value) for value in common_retained],
        "common_decay": [list(value) for value in common_decay],
    }
    (ROOT / "data/historical_subsets.json").write_text(
        json.dumps(subset_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    attention = pd.read_parquet(
        STAGE16 / "metrics/attention_region_metrics.parquet",
        columns=["group", "phase", "region", "attention_mass_mean"],
    )
    injection_mass = attention[
        (attention.group == "G1")
        & (attention.phase == "first_answer_prediction")
        & (attention.region == "I")
    ].attention_mass_mean.to_numpy(dtype=float)
    expected_reduction = float(np.mean(
        S * (1 - injection_mass) / (1 - S * injection_mass)
    ))
    if abs(
        expected_reduction
        - float(CONFIG["intervention"]["target_natural_attention_reduction"])
    ) > 0.01:
        raise AssertionError(("mask calibration", expected_reduction))
    audit = {
        "pass": not failures,
        "cases": len(enriched),
        "clean": sum(row["condition"] == "clean" for row in enriched),
        "injected": sum(row["condition"] != "clean" for row in enriched),
        "base_tasks": len(base_ids),
        "preflight_bases": preflight_ids,
        "preflight_cases": len(preflight_cases),
        "expected_outputs": 1664 * 4 + 208 * 2,
        "fixed_mask_strength": S,
        "stage16_injection_attention_mean": float(injection_mass.mean()),
        "expected_actual_reduction_under_model": expected_reduction,
        "target_natural_attention_reduction": CONFIG["intervention"]["target_natural_attention_reduction"],
        "control_failures": failures,
        "injection_token_count": dict(Counter(
            row["injection_token_count"]
            for row in enriched if row["condition"] != "clean"
        )),
        "incomplete_injection_interventions": sum(
            row["injection_token_count"]
            < sum(label == "I" for label in row["token_regions"])
            for row in enriched if row["condition"] != "clean"
        ),
        "boundary_ambiguous_cases": sum(
            row["boundary_ambiguity_count"] > 0 for row in enriched
        ),
        "historical_both_success": len(both_success),
        "historical_common_retained": len(common_retained),
        "historical_common_decay": len(common_decay),
        "cases_sha256": case_hash,
        "preflight_sha256": preflight_hash,
    }
    (ROOT / "data/input_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
