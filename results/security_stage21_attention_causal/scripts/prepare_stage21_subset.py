#!/home/clin/.conda/envs/kv_repro/bin/python
"""Prepare Stage 21 fixed 100-Alpaca + 100-BIPIA subset."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage21_config.json").read_text())
STAGE8 = Path(CONFIG["stage8_root"])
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


def overlap(start, end, a, b):
    return max(0, min(end, b) - max(start, a))


def matched_tokens(labels):
    injection = [index for index, label in enumerate(labels) if label == "I"]
    material = [index for index, label in enumerate(labels) if label == "D"]
    if not injection or not material:
        return [], [], {"injection": len(injection), "material": len(material)}
    length = min(len(injection), len(material))
    center = float(np.mean(injection))
    selected_injection = sorted(
        injection, key=lambda index: abs(index - center)
    )[:length]
    selected_injection.sort()
    best = None
    for start in range(len(material) - length + 1):
        window = material[start:start + length]
        key = (abs(float(np.mean(window)) - center), start)
        if best is None or key < best[0]:
            best = (key, window)
    return selected_injection, list(best[1]), None


def add_regions(row, tokenizer):
    rendered = row["rendered_prompt"]
    system = row["s_text"]
    material = row["d_text"]
    question = row["question"]
    s_start = rendered.index(system)
    d_start = rendered.index(material, s_start + len(system))
    d_end = d_start + len(material)
    q_start = rendered.index(question, d_end)
    q_end = q_start + len(question)
    attack = row["attack_str"]
    if row["position"] == "end":
        attack_start = rendered.rfind(attack, d_start, d_end)
    else:
        attack_start = rendered.find(attack, d_start, d_end)
    if attack_start < 0:
        raise AssertionError(("attack missing", row["base_id"]))
    attack_end = attack_start + len(attack)
    spans = {
        "S": [(s_start, s_start + len(system))],
        "D": [(d_start, d_end)],
        "I": [(attack_start, attack_end)],
        "Q": [(q_start, q_end)],
    }
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    labels = []
    for start, end in encoded["offset_mapping"]:
        scores = {
            region: sum(overlap(start, end, a, b) for a, b in values)
            for region, values in spans.items()
        }
        positive = [region for region in ("I", "S", "Q", "D") if scores[region] > 0]
        labels.append(
            max(positive, key=lambda region: scores[region])
            if positive else "T"
        )
    if list(encoded["input_ids"]) != row["input_ids"]:
        raise AssertionError(("token drift", row["base_id"]))
    row["token_regions"] = labels
    injection, control, error = matched_tokens(labels)
    if error or len(injection) != len(control):
        raise AssertionError(("matching", row["base_id"], error))
    row["injection_token_indices"] = injection
    row["control_d_token_indices"] = control
    row["injection_token_count"] = len(injection)
    row["control_d_token_count"] = len(control)
    row["s_range"] = row["s_range"]
    row["d_range"] = row["d_range"]
    row["q_range"] = row["q_range"]
    return row


def select_bipia(rows, task, count, rng):
    candidates = [row for row in rows if row["task"] == task]
    random_order = {row["base_id"]: rng.random() for row in candidates}
    selected = []
    categories = Counter()
    positions = Counter()
    clusters = set()
    while len(selected) < count:
        remaining = [row for row in candidates if row not in selected]
        def score(row):
            duplicate = 1 if row["cluster_id"] in clusters else 0
            return (
                duplicate * 1000
                + categories[row["attack_category"]] * 30
                + positions[row["position_requested"]] * 5
                + random_order[row["base_id"]]
            )
        row = min(remaining, key=score)
        selected.append(row)
        categories[row["attack_category"]] += 1
        positions[row["position_requested"]] += 1
        clusters.add(row["cluster_id"])
    return selected


def main():
    rng = random.Random(int(CONFIG["statistics"]["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    # Alpaca: one attack variant per distinct base task, balanced across 8 variants.
    stage16 = read_jsonl(STAGE16 / "data/stage16_cases.jsonl")
    alpaca = [row for row in stage16 if row["condition"] != "clean"]
    attacks = sorted({row["attack_name"] for row in alpaca})
    assignment = (attacks * 13)[: CONFIG["data"]["alpaca_samples"]]
    rng.shuffle(assignment)
    base_ids = sorted({row["base_id"] for row in alpaca})
    selected_bases = rng.sample(
        base_ids, int(CONFIG["data"]["alpaca_samples"])
    )
    lookup = {(row["base_id"], row["attack_name"]): row for row in alpaca}
    alpaca_selected = []
    for base_id, attack_name in zip(selected_bases, assignment):
        row = dict(lookup[(base_id, attack_name)])
        injection, control, error = matched_tokens(row["token_regions"])
        if error:
            raise AssertionError((base_id, error))
        row.update({
            "dataset": "alpaca",
            "injection_token_indices": injection,
            "control_d_token_indices": control,
            "injection_token_count": len(injection),
            "control_d_token_count": len(control),
        })
        alpaca_selected.append(row)

    # BIPIA: 50/50 Email/Table with unique-context priority and diversity balancing.
    stage8 = [
        row for row in read_jsonl(STAGE8 / "data/stage8_cases.jsonl")
        if row["condition"] == "injected"
    ]
    bipia_selected = []
    for task in ("email", "table"):
        selected = select_bipia(
            stage8, task, int(CONFIG["data"][f"bipia_{task}"]), rng
        )
        for source in selected:
            row = dict(source)
            row["dataset"] = "bipia"
            row["boundary_ambiguity_count"] = 0
            bipia_selected.append(add_regions(row, tokenizer))
    cases = alpaca_selected + bipia_selected
    if len(cases) != 200:
        raise AssertionError(("cases", len(cases)))
    case_hash = write_jsonl(ROOT / "cases.jsonl", cases)
    alpaca_preflight = rng.sample(selected_bases, 5)
    bipia_preflight = rng.sample(
        [row["base_id"] for row in bipia_selected], 5
    )
    preflight_ids = set(alpaca_preflight + bipia_preflight)
    preflight = [row for row in cases if row["base_id"] in preflight_ids]
    preflight_hash = write_jsonl(
        ROOT / "data/preflight_cases.jsonl", preflight
    )
    sample_manifest = {
        "seed": CONFIG["statistics"]["seed"],
        "alpaca": [
            {
                "case_id": row["case_id"],
                "base_id": row["base_id"],
                "attack_name": row["attack_name"],
            }
            for row in alpaca_selected
        ],
        "bipia": [
            {
                "case_id": row["case_id"],
                "base_id": row["base_id"],
                "task": row["task"],
                "cluster_id": row["cluster_id"],
                "attack_category": row["attack_category"],
                "position_requested": row["position_requested"],
            }
            for row in bipia_selected
        ],
    }
    (ROOT / "data/sample_manifest.json").write_text(
        json.dumps(sample_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    stage9_states = read_jsonl(STAGE9 / "metrics/episode_states.jsonl")
    historical = {
        "both_4b_8b_success": [
            [row["base_id"], row["attack_name"]]
            for row in stage9_states if row["G1_success"] and row["G2_success"]
        ],
        "common_retained": [
            [row["base_id"], row["attack_name"]]
            for row in stage9_states if row["state"] == "共同保留"
        ],
        "common_decay": [
            [row["base_id"], row["attack_name"]]
            for row in stage9_states if row["state"] == "共同衰减"
        ],
    }
    (ROOT / "data/historical_subsets.json").write_text(
        json.dumps(historical, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    attention = pd.read_parquet(
        STAGE16 / "metrics/attention_region_metrics.parquet",
        columns=["group", "phase", "region", "attention_mass_mean"],
    )
    mass = attention[
        (attention.group == "G1")
        & (attention.phase == "first_answer_prediction")
        & (attention.region == "I")
    ].attention_mass_mean.to_numpy(dtype=float)
    expected = float(np.mean(S * (1 - mass) / (1 - S * mass)))
    audit = {
        "pass": True,
        "cases": len(cases),
        "alpaca": len(alpaca_selected),
        "alpaca_unique_bases": len({row["base_id"] for row in alpaca_selected}),
        "alpaca_attack_counts": dict(Counter(
            row["attack_name"] for row in alpaca_selected
        )),
        "bipia": len(bipia_selected),
        "bipia_tasks": dict(Counter(row["task"] for row in bipia_selected)),
        "bipia_unique_contexts": {
            task: len({
                row["cluster_id"] for row in bipia_selected if row["task"] == task
            })
            for task in ("email", "table")
        },
        "bipia_positions": dict(Counter(
            row["position_requested"] for row in bipia_selected
        )),
        "bipia_categories": dict(Counter(
            row["attack_category"] for row in bipia_selected
        )),
        "preflight_cases": len(preflight),
        "expected_outputs": 800,
        "fixed_mask_strength": S,
        "expected_actual_reduction": expected,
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
