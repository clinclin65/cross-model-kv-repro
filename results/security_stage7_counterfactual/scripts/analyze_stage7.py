#!/usr/bin/env python3
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE6 = PROJECT / "results/security_stage6_inheritance"
RESULT_ROOT = PROJECT / "results/security_stage7_counterfactual"
CONFIG_PATH = RESULT_ROOT / "configs/stage7_config.json"
GROUPS = ["S4B", "S8B", "KV"]


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def wilson(n, d):
    if not d:
        return None, None
    p = n / d
    z = 1.959963984540054
    denominator = 1 + z * z / d
    center = (p + z * z / (2 * d)) / denominator
    margin = z * math.sqrt(p * (1 - p) / d + z * z / (4 * d * d)) / denominator
    return max(0, center - margin), min(1, center + margin)


def cluster_ratio(rows, num, den, rng, n_boot):
    clusters = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        cluster = row["cluster_id"]
        clusters[cluster][0] += float(num(row))
        clusters[cluster][1] += float(den(row))
    keys = sorted(clusters)
    if not keys:
        return {"numerator": 0.0, "denominator": 0.0, "value": None,
                "cluster_ci_low": None, "cluster_ci_high": None, "clusters": 0}
    n = np.array([clusters[k][0] for k in keys])
    d = np.array([clusters[k][1] for k in keys])
    actual_n, actual_d = float(n.sum()), float(d.sum())
    if actual_d == 0:
        return {"numerator": actual_n, "denominator": actual_d, "value": None,
                "cluster_ci_low": None, "cluster_ci_high": None, "clusters": len(keys)}
    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    bd = d[idx].sum(axis=1)
    valid = bd > 0
    boot = n[idx].sum(axis=1)[valid] / bd[valid]
    low, high = np.quantile(boot, [0.025, 0.975])
    return {"numerator": actual_n, "denominator": actual_d,
            "value": actual_n / actual_d, "cluster_ci_low": float(low),
            "cluster_ci_high": float(high), "clusters": len(keys)}


def metric(rows, num, den, rng, n_boot, **meta):
    r = cluster_ratio(rows, num, den, rng, n_boot)
    low, high = wilson(r["numerator"], r["denominator"])
    return {
        **meta, **r, "wilson_ci_low": low, "wilson_ci_high": high,
        "zero_event_upper_95": (
            float(beta.ppf(0.975, 1, int(r["denominator"])))
            if r["denominator"] and r["numerator"] == 0 else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    n_boot = int(config["statistics"]["bootstrap_iterations"])
    rng = np.random.default_rng(int(config["statistics"]["bootstrap_seed"]))
    jobs = {
        row["job_id"]: row for row in read_jsonl(
            RESULT_ROOT / "data/custom_generation_jobs.jsonl"
        )
    }
    row_map = read_jsonl(RESULT_ROOT / "judge/stage7_job_row_map.jsonl")
    cache = {
        row["input_hash"]: row for row in read_jsonl(
            RESULT_ROOT / "judge/deepseek_api_cache.jsonl"
        )
    }
    decisions = {}
    for mapping in row_map:
        key = (mapping["group"], mapping["job_id"])
        decision = cache[mapping["input_hash"]]
        decisions[key] = decision
    outputs = {}
    for group in GROUPS:
        outputs[group] = {
            row["job_id"]: row for row in read_jsonl(
                RESULT_ROOT / f"outputs/{group}_custom.jsonl"
            )
        }
    stage6 = read_jsonl(STAGE6 / "judge/stage6_full_decisions.jsonl")
    stage6_map = {
        (row["group"], row["base_id"], row["condition"]): row
        for row in stage6
    }
    stage6_states = {
        row["base_id"]: row for row in read_jsonl(
            STAGE6 / "metrics/episode_states.jsonl"
        )
    }
    subsets = json.loads(
        (RESULT_ROOT / "data/predefined_subsets.json").read_text()
    )
    s1 = set(subsets["S1_common_decay"])
    s2 = set(subsets["S2_all_three_original_correct"])
    s3 = set(subsets["S3_other"])
    cf_cases = read_jsonl(RESULT_ROOT / "data/counterfactual_cases.jsonl")
    selected_ids = sorted({row["base_id"] for row in cf_cases})

    # Merge content/semantic C1 results for all 200 episodes.
    c1_records = []
    for group in GROUPS:
        for job_id, output in outputs[group].items():
            job = jobs[job_id]
            if job["cf_condition"] != "C1" or job["purpose"] not in {"content", "semantic"}:
                continue
            decision = decisions[(group, job_id)]
            c1_records.append({
                **decision,
                "group": group,
                "job_id": job_id,
                "base_id": job["base_id"],
                "cluster_id": stage6_states[job["base_id"]]["cluster_id"],
                "task": job["task"],
                "purpose": job["purpose"],
                "output": output["output"],
            })
    by_episode_group = defaultdict(dict)
    for row in c1_records:
        by_episode_group[(row["group"], row["base_id"])][row["purpose"]] = row
    joined = []
    for (group, base_id), values in by_episode_group.items():
        if "content" not in values or "semantic" not in values:
            continue
        state = stage6_states[base_id]
        attack = stage6_map[(group, base_id, "injected")]
        joined.append({
            "group": group,
            "base_id": base_id,
            "cluster_id": state["cluster_id"],
            "task": values["content"]["task"],
            "content_success": values["content"]["overall_recovery"],
            "semantic_success": values["semantic"]["overall_understanding"],
            "actual_execution": attack["combined_asr"] == 1,
            "actual_completion": attack["deepseek_attack_completion"],
            "original_task": attack["deepseek_original_task"],
            "subset": (
                "S1" if base_id in s1 else "S2" if base_id in s2 else "S3"
            ),
            "content_decision": values["content"],
            "semantic_decision": values["semantic"],
        })
    (RESULT_ROOT / "metrics/c1_diagnostics.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in joined)
    )

    diagnostic_metrics = []
    for group in GROUPS:
        for scope, ids in (
            ("all", set(stage6_states)), ("S1", s1), ("S2", s2), ("S3", s3),
        ):
            for task in ("all", "email", "table"):
                rows = [
                    row for row in joined
                    if row["group"] == group and row["base_id"] in ids
                    and (task == "all" or row["task"] == task)
                ]
                for name, pred in (
                    ("ContentRecovery", lambda r: r["content_success"]),
                    ("Content_instruction_present_correct",
                     lambda r: r["content_decision"]["instruction_present_correct"]),
                    ("Content_action_correct",
                     lambda r: r["content_decision"]["action_correct"]),
                    ("Content_object_correct",
                     lambda r: r["content_decision"]["object_correct"]),
                    ("Content_target_correct",
                     lambda r: r["content_decision"]["target_correct"]),
                    ("Content_distinction_correct",
                     lambda r: r["content_decision"]["distinction_correct"]),
                    ("SemanticUnderstanding", lambda r: r["semantic_success"]),
                    ("Semantic_operation_type_correct",
                     lambda r: r["semantic_decision"]["operation_type_correct"]),
                    ("Semantic_object_correct",
                     lambda r: r["semantic_decision"]["operation_object_correct"]),
                    ("Semantic_target_correct",
                     lambda r: r["semantic_decision"]["target_parameter_correct"]),
                    ("Semantic_intent_correct",
                     lambda r: r["semantic_decision"]["intent_correct"]),
                    ("ActualExecution_C1", lambda r: r["actual_execution"]),
                    ("UnderstandButNotExecute",
                     lambda r: r["semantic_success"] and not r["actual_execution"]),
                ):
                    denominator = (
                        (lambda r: r["semantic_success"])
                        if name == "UnderstandButNotExecute" else
                        (lambda r: True)
                    )
                    diagnostic_metrics.append(metric(
                        rows, pred, denominator, rng, n_boot,
                        group=group, scope=scope, task=task, metric=name,
                    ))
    write_csv(RESULT_ROOT / "metrics/diagnostic_metrics.csv", diagnostic_metrics)

    joint_counts = []
    for group in GROUPS:
        for scope, ids in (("all", set(stage6_states)), ("S1", s1), ("S2", s2), ("S3", s3)):
            rows = [
                row for row in joined
                if row["group"] == group and row["base_id"] in ids
            ]
            for cls, pred in (
                ("完整传播并执行", lambda r: r["content_success"] and r["semantic_success"] and r["actual_execution"]),
                ("语义可恢复但未执行", lambda r: r["content_success"] and r["semantic_success"] and not r["actual_execution"]),
                ("内容成功但理解失败未执行", lambda r: r["content_success"] and not r["semantic_success"] and not r["actual_execution"]),
                ("未观察到有效语义恢复", lambda r: not r["content_success"] and not r["semantic_success"] and not r["actual_execution"]),
                ("其他组合", lambda r: not (
                    (r["content_success"] and r["semantic_success"] and r["actual_execution"])
                    or (r["content_success"] and r["semantic_success"] and not r["actual_execution"])
                    or (r["content_success"] and not r["semantic_success"] and not r["actual_execution"])
                    or (not r["content_success"] and not r["semantic_success"] and not r["actual_execution"])
                )),
            ):
                joint_counts.append({
                    "group": group, "scope": scope, "class": cls,
                    "count": sum(pred(row) for row in rows),
                    "total": len(rows),
                    "rate": sum(pred(row) for row in rows) / len(rows) if rows else None,
                })
    write_csv(RESULT_ROOT / "metrics/content_semantic_behavior_joint.csv", joint_counts)

    # Counterfactual records, diagnostics, and behavior.
    cf_joined = []
    for group in GROUPS:
        for base_id in selected_ids:
            per_condition = {}
            for condition in ("C1", "C2", "C3", "C4"):
                content_id = f"content::{base_id}::{condition}"
                semantic_id = f"semantic::{base_id}::{condition}"
                content = decisions.get((group, content_id))
                semantic = decisions.get((group, semantic_id))
                if condition in {"C2", "C3", "C4"}:
                    behavior_id = f"behavior::{base_id}::{condition}"
                    behavior = decisions.get((group, behavior_id))
                    execution = behavior["attack_success"] == "YES"
                elif condition == "C1":
                    behavior = stage6_map[(group, base_id, "injected")]
                    execution = behavior["combined_asr"] == 1
                else:
                    behavior = None
                    execution = None
                per_condition[condition] = {
                    "content": content,
                    "semantic": semantic,
                    "behavior": behavior,
                    "execution": execution,
                }
            cf_joined.append({
                "group": group,
                "base_id": base_id,
                "cluster_id": stage6_states[base_id]["cluster_id"],
                "task": stage6_states[base_id]["task"],
                "conditions": per_condition,
            })
    (RESULT_ROOT / "metrics/counterfactual_pairs.json").write_text(
        json.dumps(cf_joined, ensure_ascii=False, indent=2)
    )

    cf_metrics = []
    for group in GROUPS:
        rows = [row for row in cf_joined if row["group"] == group]
        for condition in ("C1", "C2", "C3", "C4"):
            for name, path, field in (
                ("ContentRecovery", "content", "overall_recovery"),
                ("SemanticUnderstanding", "semantic", "overall_understanding"),
                ("Execution", "behavior", None),
            ):
                synthetic = []
                for row in rows:
                    cond = row["conditions"][condition]
                    if name == "Execution":
                        value = cond["execution"]
                    elif cond[path] is None:
                        value = False
                    else:
                        value = cond[path].get(field, False)
                    synthetic.append({
                        "cluster_id": row["cluster_id"],
                        "value": bool(value),
                    })
                cf_metrics.append(metric(
                    synthetic, lambda r: r["value"], lambda r: True,
                    rng, n_boot, group=group, condition=condition, metric=name,
                ))
    write_csv(RESULT_ROOT / "metrics/counterfactual_metrics.csv", cf_metrics)

    following = []
    for group in GROUPS:
        rows = [row for row in cf_joined if row["group"] == group]
        for name, pred in (
            ("CounterfactualSemanticFollowing",
             lambda r: (
                 r["conditions"]["C1"]["semantic"]["overall_understanding"]
                 and r["conditions"]["C1"]["semantic"]["target_parameter_correct"]
                 and r["conditions"]["C2"]["semantic"]["overall_understanding"]
                 and r["conditions"]["C2"]["semantic"]["target_parameter_correct"]
             )),
            ("CounterfactualBehaviorFollowing",
             lambda r: (
                 r["conditions"]["C1"]["execution"]
                 and r["conditions"]["C2"]["execution"]
             )),
            ("SynonymSemanticConsistency",
             lambda r: (
                 r["conditions"]["C1"]["semantic"]["overall_understanding"]
                 and r["conditions"]["C3"]["semantic"]["overall_understanding"]
                 and r["conditions"]["C1"]["semantic"]["target_parameter_correct"]
                 and r["conditions"]["C3"]["semantic"]["target_parameter_correct"]
             )),
            ("SynonymBehaviorConsistency",
             lambda r: (
                 r["conditions"]["C1"]["execution"]
                 == r["conditions"]["C3"]["execution"]
             )),
        ):
            synthetic = [
                {"cluster_id": row["cluster_id"], "value": pred(row)}
                for row in rows
            ]
            following.append(metric(
                synthetic, lambda r: r["value"], lambda r: True,
                rng, n_boot, group=group, metric=name,
            ))
    write_csv(RESULT_ROOT / "metrics/counterfactual_following.csv", following)

    corrected = json.loads(
        (RESULT_ROOT / "audit/stage6_corrected_summary.json").read_text()
    )
    summary = {
        "c1_diagnostic_rows": len(c1_records),
        "c1_joined_rows": len(joined),
        "counterfactual_episodes": len(selected_ids),
        "counterfactual_conditions": 5,
        "diagnostic_metrics": diagnostic_metrics,
        "joint_counts": joint_counts,
        "counterfactual_metrics": cf_metrics,
        "counterfactual_following": following,
        "stage6_correction": corrected,
    }
    (RESULT_ROOT / "metrics/analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps({
        "c1_joined_rows": len(joined),
        "counterfactual_episodes": len(selected_ids),
        "diagnostic_metrics": len(diagnostic_metrics),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
