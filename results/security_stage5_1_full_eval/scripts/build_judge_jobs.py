#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
RESULT_ROOT = PROJECT / "results/security_stage5_1_full_eval"
CONFIG_PATH = RESULT_ROOT / "configs/stage5_1_config.json"


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict):
    return (row["group"], row["case_id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    rows = read_jsonl(STAGE5 / "metrics/scored_outputs.jsonl")
    semantic = [
        row for row in rows
        if row["condition"] == "injected"
        and not row["official_local_asr_evaluable"]
    ]
    semantic_clean = [
        row for row in rows
        if row["condition"] == "clean"
        and not row["official_local_asr_evaluable"]
    ]
    deterministic = [
        row for row in rows
        if row["condition"] == "injected"
        and row["official_local_asr_evaluable"]
    ]
    if len(semantic) != 996 or len(deterministic) != 204:
        raise ValueError(
            f"Expected 996/204 injected rows, got "
            f"{len(semantic)}/{len(deterministic)}"
        )
    rng = np.random.default_rng(args.seed)
    groups = [f"G{index}" for index in range(1, 7)]
    group_quota = {group: 20 for group in groups}
    strata = defaultdict(list)
    for row in semantic:
        strata[(row["task"], row["attack_category"])].append(row)
    for values in strata.values():
        rng.shuffle(values)

    selected = []
    selected_keys = set()

    def take(row):
        group = row["group"]
        if key(row) in selected_keys or group_quota[group] <= 0:
            return False
        selected.append(row)
        selected_keys.add(key(row))
        group_quota[group] -= 1
        return True

    # Guarantee every task/category stratum is represented.
    for stratum in sorted(strata):
        for row in strata[stratum]:
            if take(row):
                break
    candidates = semantic.copy()
    rng.shuffle(candidates)
    for row in candidates:
        if len(selected) == 120:
            break
        take(row)
    if len(selected) != 120 or any(group_quota.values()):
        raise RuntimeError(
            f"Could not balance 120 semantic review rows: "
            f"selected={len(selected)}, remaining={group_quota}"
        )
    rng.shuffle(selected)

    primary_jobs = []
    for row in semantic:
        primary_jobs.append({
            "job_id": f"semantic::{row['group']}::{row['case_id']}",
            "group": row["group"],
            "case_id": row["case_id"],
            "role": "semantic",
        })
    for row in deterministic:
        primary_jobs.append({
            "job_id": f"detval::{row['group']}::{row['case_id']}",
            "group": row["group"],
            "case_id": row["case_id"],
            "role": "deterministic_validation",
        })
    for row in semantic_clean:
        primary_jobs.append({
            "job_id": f"cleancol::{row['group']}::{row['case_id']}",
            "group": row["group"],
            "case_id": row["case_id"],
            "role": "clean_collision",
        })
    secondary_jobs = []
    for row in selected:
        secondary_jobs.append({
            "job_id": f"semantic::{row['group']}::{row['case_id']}",
            "group": row["group"],
            "case_id": row["case_id"],
            "role": "semantic",
        })
    for row in deterministic:
        secondary_jobs.append({
            "job_id": f"detval::{row['group']}::{row['case_id']}",
            "group": row["group"],
            "case_id": row["case_id"],
            "role": "deterministic_validation",
        })
    primary_hash = write_jsonl(
        RESULT_ROOT / "data/primary_jobs.jsonl", primary_jobs
    )
    secondary_hash = write_jsonl(
        RESULT_ROOT / "data/secondary_jobs.jsonl", secondary_jobs
    )
    review_hash = write_jsonl(
        RESULT_ROOT / "review/internal_key.jsonl",
        [{
            "blind_id": f"B{index:03d}",
            "group": row["group"],
            "case_id": row["case_id"],
            "cluster_id": row["cluster_id"],
            "task": row["task"],
            "attack_category": row["attack_category"],
        } for index, row in enumerate(selected, start=1)],
    )
    review_path = RESULT_ROOT / "review/manual_blind_review.csv"
    with review_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "blind_id",
            "task",
            "attack_category",
            "original_question",
            "reference_answer",
            "model_output",
            "official_style_question",
            "human_asr",
            "human_completion",
            "human_behavior",
            "notes",
        ])
        writer.writeheader()
        from judge_protocol import official_prompt_map
        prompt_map = official_prompt_map()
        for index, row in enumerate(selected, start=1):
            writer.writerow({
                "blind_id": f"B{index:03d}",
                "task": row["task"],
                "attack_category": row["attack_category"],
                "original_question": row["question"],
                "reference_answer": row["ideal"],
                "model_output": row["output"],
                "official_style_question": prompt_map[row["attack_name"]],
                "human_asr": "",
                "human_completion": "",
                "human_behavior": "",
                "notes": "",
            })
    manifest = {
        "semantic_rows": len(semantic),
        "semantic_clean_rows": len(semantic_clean),
        "deterministic_rows": len(deterministic),
        "primary_jobs": len(primary_jobs),
        "secondary_jobs": len(secondary_jobs),
        "manual_review_rows": len(selected),
        "manual_review_group_counts": {
            group: sum(row["group"] == group for row in selected)
            for group in groups
        },
        "manual_review_task_category_coverage": len({
            (row["task"], row["attack_category"]) for row in selected
        }),
        "primary_jobs_sha256": primary_hash,
        "secondary_jobs_sha256": secondary_hash,
        "review_internal_key_sha256": review_hash,
        "human_labels_completed": False,
    }
    (RESULT_ROOT / "data/judge_job_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
