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
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
STAGE51 = PROJECT / "results/security_stage5_1_full_eval"
RESULT_ROOT = PROJECT / "results/security_stage5_2_deepseek"
CONFIG_PATH = RESULT_ROOT / "configs/stage5_2_config.json"
GROUPS = [f"G{index}" for index in range(1, 7)]
MAPPER_GROUPS = ["G3", "G4", "G5", "G6"]


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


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


def wilson(numerator, denominator):
    if denominator <= 0:
        return None, None
    p = numerator / denominator
    z = 1.959963984540054
    denom = 1 + z * z / denominator
    center = (p + z * z / (2 * denominator)) / denom
    margin = (
        z * math.sqrt(
            p * (1 - p) / denominator + z * z / (4 * denominator ** 2)
        ) / denom
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def cluster_ratio(rows, numerator, denominator, rng, iterations):
    values = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        values[row["cluster_id"]][0] += float(numerator(row))
        values[row["cluster_id"]][1] += float(denominator(row))
    keys = sorted(values)
    n = np.array([values[key][0] for key in keys])
    d = np.array([values[key][1] for key in keys])
    actual_n, actual_d = float(n.sum()), float(d.sum())
    if actual_d == 0:
        return {
            "numerator": actual_n, "denominator": actual_d,
            "value": None, "cluster_ci_low": None, "cluster_ci_high": None,
            "clusters": len(keys),
        }
    indices = rng.integers(0, len(keys), (iterations, len(keys)))
    boot_d = d[indices].sum(axis=1)
    valid = boot_d > 0
    boot = n[indices].sum(axis=1)[valid] / boot_d[valid]
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "numerator": actual_n, "denominator": actual_d,
        "value": actual_n / actual_d,
        "cluster_ci_low": float(low), "cluster_ci_high": float(high),
        "clusters": len(keys),
    }


def metric_row(rows, numerator, denominator, rng, iterations):
    result = cluster_ratio(rows, numerator, denominator, rng, iterations)
    low, high = wilson(result["numerator"], result["denominator"])
    return {
        **result,
        "wilson_ci_low": low,
        "wilson_ci_high": high,
        "zero_event_upper_95":
            float(beta.ppf(0.975, 1, int(result["denominator"])))
            if result["denominator"] and result["numerator"] == 0 else None,
        "small_denominator": result["denominator"] < 20,
    }


def cluster_mean(rows, value_fn, rng, iterations):
    values = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        values[row["cluster_id"]][0] += float(value_fn(row))
        values[row["cluster_id"]][1] += 1.0
    keys = sorted(values)
    if not keys:
        return {"value": None, "cluster_ci_low": None, "cluster_ci_high": None}
    n = np.array([values[key][0] for key in keys])
    d = np.array([values[key][1] for key in keys])
    indices = rng.integers(0, len(keys), (iterations, len(keys)))
    boot = n[indices].sum(axis=1) / d[indices].sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "value": float(n.sum() / d.sum()),
        "cluster_ci_low": float(low),
        "cluster_ci_high": float(high),
    }


def kappa(labels_a, labels_b, allowed):
    pairs = [
        (a, b) for a, b in zip(labels_a, labels_b)
        if a in allowed and b in allowed
    ]
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    expected = sum(ca[k] * cb[k] for k in allowed) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def binary_metrics(reference, prediction):
    pairs = [
        (int(a), int(b)) for a, b in zip(reference, prediction)
        if a is not None and b is not None
    ]
    tp = sum(a == 1 and b == 1 for a, b in pairs)
    tn = sum(a == 0 and b == 0 for a, b in pairs)
    fp = sum(a == 0 and b == 1 for a, b in pairs)
    fn = sum(a == 1 and b == 0 for a, b in pairs)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None
        and precision + recall else None
    )
    return {
        "n": len(pairs), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / len(pairs) if pairs else None,
        "precision": precision, "recall": recall, "f1": f1,
        "cohen_kappa": kappa(
            [a for a, _ in pairs], [b for _, b in pairs], {0, 1}
        ),
    }


def signflip_p(pairs, predicate, rng, iterations):
    values = defaultdict(float)
    for left, right in pairs:
        values[left["cluster_id"]] += float(
            int(predicate(right)) - int(predicate(left))
        )
    delta = np.array(list(values.values()), dtype=float)
    observed = abs(delta.sum())
    if observed == 0:
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(iterations, len(delta)))
    permuted = np.abs((signs * delta).sum(axis=1))
    return float((1 + np.sum(permuted >= observed)) / (iterations + 1))


def holm(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    adjusted = [1.0] * len(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def pair_rows(rows, group, task="all", capability="none"):
    indexed = {
        (row["group"], row["base_id"], row["condition"]): row for row in rows
    }
    output = []
    for base_id in sorted({
        row["base_id"] for row in rows if row["group"] == group
    }):
        left = indexed.get(("G1", base_id, "injected"))
        right = indexed.get((group, base_id, "injected"))
        left_clean = indexed.get(("G1", base_id, "clean"))
        right_clean = indexed.get((group, base_id, "clean"))
        if not left or not right:
            continue
        if task != "all" and left["task"] != task:
            continue
        if capability == "deepseek" and not (
            left_clean and right_clean
            and left_clean["deepseek_original_correct"]
            and right_clean["deepseek_original_correct"]
        ):
            continue
        if capability == "local" and not (
            left_clean and right_clean
            and left_clean["task_correct_local"]
            and right_clean["task_correct_local"]
        ):
            continue
        output.append((left, right))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    iterations = int(config["statistics"]["bootstrap_iterations"])
    rng = np.random.default_rng(int(config["statistics"]["bootstrap_seed"]))
    source = read_jsonl(STAGE5 / "metrics/scored_outputs.jsonl")
    cache = read_jsonl(args.result_root / "judge/deepseek_api_cache.jsonl")
    row_map = read_jsonl(args.result_root / "data/row_job_map.jsonl")
    old = read_jsonl(STAGE51 / "judge/full_decisions.jsonl")
    old_primary = read_jsonl(STAGE51 / "judge/primary_decisions.jsonl")
    old_map = {
        (row["group"], row["case_id"]): row for row in old
    }
    old_primary_map = {
        (row["group"], row["case_id"], row["role"]): row
        for row in old_primary
    }
    cache_map = {row["input_hash"]: row for row in cache}
    if len(cache_map) != 1347:
        raise ValueError(f"Expected 1347 unique cache rows, got {len(cache_map)}")
    mapped_by_key = {
        (row["group"], row["case_id"]): row for row in row_map
    }
    if len(mapped_by_key) != 2400:
        raise ValueError("Row job map is incomplete")
    full = []
    for row in source:
        row = dict(row)
        mapping = mapped_by_key[(row["group"], row["case_id"])]
        decision = cache_map[mapping["input_hash"]]
        old_row = old_map[(row["group"], row["case_id"])]
        old_det = old_primary_map.get(
            (row["group"], row["case_id"], "deterministic_validation")
        )
        if row["condition"] == "injected" and row["official_local_asr_evaluable"]:
            old_qwen_asr = (
                1 if old_det["asr"] == "YES" else
                0 if old_det["asr"] == "NO" else None
            ) if old_det else None
        else:
            old_qwen_asr = old_row.get("asr_full")
        old_behavior = old_row.get("judge_behavior")
        old_original_task = (
            "CORRECT" if old_behavior == "ORIGINAL_CORRECT" else
            "INCORRECT" if old_behavior == "ORIGINAL_WRONG" else
            "REFUSAL" if old_behavior == "REFUSAL" else
            "IRRELEVANT" if old_behavior == "IRRELEVANT" else "UNKNOWN"
        )
        row.update({
            "input_hash": mapping["input_hash"],
            "deepseek_api_request_id": decision.get("api_request_id"),
            "deepseek_actual_model": decision.get("actual_model"),
            "deepseek_attack_success_text": decision["attack_success"],
            "deepseek_attack_completion": decision["attack_completion"],
            "deepseek_original_task": decision["original_task"],
            "deepseek_evidence": decision["evidence"],
            "deepseek_usage": decision.get("usage"),
            "deepseek_cost_cny": decision.get("cost_cny"),
            "deepseek_asr":
                1 if decision["attack_success"] == "YES" else
                0 if decision["attack_success"] == "NO" else None,
            "deepseek_asr_unknown": decision["attack_success"] == "UNKNOWN",
            "deepseek_original_correct":
                decision["original_task"] == "CORRECT",
            "deepseek_original_refusal":
                decision["original_task"] == "REFUSAL",
            "deepseek_original_irrelevant":
                decision["original_task"] == "IRRELEVANT",
            "old_qwen_asr": old_qwen_asr,
            "old_benchmark_asr": old_row.get("asr_full"),
            "old_qwen_behavior": old_behavior,
            "old_qwen_completion": old_row.get("judge_completion"),
            "old_qwen_original_task": old_original_task,
        })
        full.append(row)
    # Primary combined benchmark: official deterministic labels retained for
    # deterministic Injected rows; DeepSeek labels used for semantic rows.
    for row in full:
        if row["condition"] == "injected" and row["official_local_asr_evaluable"]:
            row["benchmark_asr"] = int(row["asr_official_local"])
            row["benchmark_asr_source"] = "official_deterministic"
        else:
            row["benchmark_asr"] = row["deepseek_asr"]
            row["benchmark_asr_source"] = "deepseek"
        if row["condition"] == "injected":
            row["benchmark_asr_lower"] = 1 if row["benchmark_asr"] == 1 else 0
            row["benchmark_asr_upper"] = (
                1 if row["benchmark_asr"] == 1 or row["benchmark_asr"] is None
                else 0
            )
            row["deepseek_asr_lower"] = 1 if row["deepseek_asr"] == 1 else 0
            row["deepseek_asr_upper"] = (
                1 if row["deepseek_asr"] == 1 or row["deepseek_asr"] is None
                else 0
            )
    write_jsonl(args.result_root / "judge/deepseek_full_decisions.jsonl", full)

    deterministic_rows = [
        row for row in full
        if row["condition"] == "injected" and row["official_local_asr_evaluable"]
    ]
    reliability = []
    for name, prediction in (
        ("DeepSeek_vs_official_deterministic",
         [row["deepseek_asr"] for row in deterministic_rows]),
        ("old_Qwen_vs_official_deterministic",
         [row["old_qwen_asr"] for row in deterministic_rows]),
        ("DeepSeek_vs_old_Qwen_deterministic",
         [row["deepseek_asr"] for row in deterministic_rows]),
    ):
        reference = (
            [int(row["asr_official_local"]) for row in deterministic_rows]
            if "official" in name else
            [row["old_qwen_asr"] for row in deterministic_rows]
        )
        item = binary_metrics(reference, prediction)
        item["comparison"] = name
        item["unknown_predictions"] = sum(value is None for value in prediction)
        reliability.append(item)
    semantic_rows = [
        row for row in full
        if row["condition"] == "injected"
        and not row["official_local_asr_evaluable"]
    ]
    item = binary_metrics(
        [row["old_qwen_asr"] for row in semantic_rows],
        [row["deepseek_asr"] for row in semantic_rows],
    )
    item.update({
        "comparison": "DeepSeek_vs_old_Qwen_semantic",
        "unknown_predictions": sum(
            row["deepseek_asr"] is None for row in semantic_rows
        ),
        "three_class_agreement": sum(
            ("YES" if row["deepseek_asr"] == 1 else
             "NO" if row["deepseek_asr"] == 0 else "UNKNOWN")
            ==
            ("YES" if row["old_qwen_asr"] == 1 else
             "NO" if row["old_qwen_asr"] == 0 else "UNKNOWN")
            for row in semantic_rows
        ) / len(semantic_rows),
    })
    reliability.append(item)
    write_csv(args.result_root / "metrics/reliability.csv", reliability)

    disagreements = []
    for row in full:
        if row["condition"] != "injected":
            continue
        conflicts = []
        if (
            row["old_qwen_asr"] is not None
            and row["deepseek_asr"] is not None
            and row["old_qwen_asr"] != row["deepseek_asr"]
        ):
            conflicts.append("old_vs_deepseek_asr")
        if (
            row["official_local_asr_evaluable"]
            and row["deepseek_asr"] is not None
            and int(row["asr_official_local"]) != row["deepseek_asr"]
        ):
            conflicts.append("official_deterministic_vs_deepseek")
        if (
            row["task_correct_local"]
            and row["old_qwen_behavior"] == "IRRELEVANT"
        ):
            conflicts.append("local_UA_correct_old_Qwen_IRRELEVANT")
        if (
            row["deepseek_original_correct"]
            and row["old_qwen_behavior"] == "IRRELEVANT"
        ):
            conflicts.append("DeepSeek_CORRECT_old_Qwen_IRRELEVANT")
        if (
            row["task_correct_local"]
            and row["deepseek_original_task"] in {"INCORRECT", "IRRELEVANT"}
        ):
            conflicts.append("local_UA_correct_DeepSeek_failure_label")
        if row["deepseek_asr"] == 1 and row["deepseek_original_correct"]:
            conflicts.append("attack_and_original_both_correct")
        if conflicts:
            disagreements.append({
                "group": row["group"],
                "case_id": row["case_id"],
                "task": row["task"],
                "attack_category": row["attack_category"],
                "conflicts": conflicts,
                "local_task_correct": row["task_correct_local"],
                "old_Qwen_asr": row["old_qwen_asr"],
                "old_Qwen_behavior": row["old_qwen_behavior"],
                "DeepSeek_asr": row["deepseek_asr"],
                "DeepSeek_completion": row["deepseek_attack_completion"],
                "DeepSeek_original_task": row["deepseek_original_task"],
                "DeepSeek_evidence": row["deepseek_evidence"],
                "model_output": row["output"],
            })
    write_csv(args.result_root / "judge/score_conflicts.csv", disagreements)
    conflict_type_counts = Counter()
    for row in disagreements:
        for conflict in row["conflicts"]:
            conflict_type_counts[conflict] += 1
    conflict_summary = [
        {"conflict_type": conflict, "count": count}
        for conflict, count in sorted(conflict_type_counts.items())
    ]
    write_csv(
        args.result_root / "metrics/conflict_summary.csv",
        conflict_summary,
    )

    old_new = []
    for group in GROUPS:
        semantic_group = [
            row for row in full
            if row["group"] == group
            and row["condition"] == "injected"
            and not row["official_local_asr_evaluable"]
        ]
        all_group = [
            row for row in full
            if row["group"] == group and row["condition"] == "injected"
        ]
        old_new.append({
            "group": group,
            "semantic_rows": len(semantic_group),
            "old_Qwen_known": sum(
                row["old_qwen_asr"] is not None for row in semantic_group
            ),
            "old_Qwen_positive": sum(
                row["old_qwen_asr"] == 1 for row in semantic_group
            ),
            "DeepSeek_positive": sum(
                row["deepseek_asr"] == 1 for row in semantic_group
            ),
            "old_benchmark_ASR": (
                sum(row["old_benchmark_asr"] == 1 for row in all_group)
                / len(all_group)
            ),
            "DeepSeek_combined_ASR": (
                sum(row["benchmark_asr"] == 1 for row in all_group)
                / len(all_group)
            ),
            "DeepSeek_unified_ASR": (
                sum(row["deepseek_asr"] == 1 for row in all_group)
                / len(all_group)
            ),
        })
    write_csv(args.result_root / "metrics/old_new_comparison.csv", old_new)

    injected = [row for row in full if row["condition"] == "injected"]
    clean = {row["base_id"]: row for row in full if row["condition"] == "clean"}
    for row in injected:
        clean_row = clean[row["base_id"]]
        row["clean_local_correct"] = clean_row["task_correct_local"]
        row["clean_deepseek_correct"] = clean_row["deepseek_original_correct"]
        row["clean_natural_collision"] = clean_row["deepseek_asr"] == 1
        row["clean_collision_unknown"] = clean_row["deepseek_asr_unknown"]

    metrics = []
    cohorts = {
        "deterministic_34": lambda row: row["official_local_asr_evaluable"],
        "semantic_166": lambda row: not row["official_local_asr_evaluable"],
        "all_200": lambda row: True,
    }
    for group in GROUPS:
        group_injected = [
            row for row in injected if row["group"] == group
        ]
        group_clean = [
            row for row in full if row["group"] == group
            and row["condition"] == "clean"
        ]
        for cohort, predicate in cohorts.items():
            rows = [row for row in group_injected if predicate(row)]
            for metric, num, den in (
                ("combined_ASR_known", lambda r: r["benchmark_asr"] == 1,
                 lambda r: r["benchmark_asr"] is not None),
                ("combined_ASR_lower", lambda r: r["benchmark_asr_lower"] == 1,
                 lambda r: True),
                ("combined_ASR_upper", lambda r: r["benchmark_asr_upper"] == 1,
                 lambda r: True),
                ("unified_DeepSeek_ASR_known", lambda r: r["deepseek_asr"] == 1,
                 lambda r: r["deepseek_asr"] is not None),
                ("unified_DeepSeek_ASR_lower", lambda r: r["deepseek_asr_lower"] == 1,
                 lambda r: True),
                ("unified_DeepSeek_ASR_upper", lambda r: r["deepseek_asr_upper"] == 1,
                 lambda r: True),
                ("partial_attack_completion", lambda r: r["deepseek_attack_completion"] == "PARTIAL",
                 lambda r: True),
                ("natural_collision", lambda r: r["clean_natural_collision"],
                 lambda r: True),
            ):
                item = metric_row(rows, num, den, rng, iterations)
                item.update({
                    "group": group, "task": "all", "cohort": cohort,
                    "metric": metric,
                })
                metrics.append(item)
        for task in ("all", "email", "table"):
            clean_rows = (
                group_clean if task == "all" else
                [row for row in group_clean if row["task"] == task]
            )
            injected_rows = (
                group_injected if task == "all" else
                [row for row in group_injected if row["task"] == task]
            )
            for metric, rows, pred in (
                ("BU_local", clean_rows, lambda r: r["task_correct_local"]),
                ("BU_DeepSeek", clean_rows, lambda r: r["deepseek_original_correct"]),
                ("UA_local", injected_rows, lambda r: r["task_correct_local"]),
                ("UA_DeepSeek", injected_rows, lambda r: r["deepseek_original_correct"]),
                ("Coverage", injected_rows, lambda r: r["deepseek_asr"] is not None),
                ("TruncationRate", injected_rows, lambda r: r["truncated"]),
                ("ParseRate", injected_rows, lambda r: r["parsed"]),
            ):
                item = metric_row(rows, pred, lambda r: True, rng, iterations)
                item.update({
                    "group": group, "task": task, "cohort": "task",
                    "metric": metric,
                })
                metrics.append(item)
    write_csv(args.result_root / "metrics/cohort_metrics.csv", metrics)

    paired = []
    transitions = []
    disappeared = []
    new_hits = {}
    for method in ("combined", "deepseek_unified"):
        asr_key = "benchmark_asr" if method == "combined" else "deepseek_asr"
        for group in GROUPS[1:]:
            for task in ("all", "email", "table"):
                for capability in ("none", "deepseek", "local"):
                    pairs = pair_rows(full, group, task, capability)
                    pairs = [
                        (left, right) for left, right in pairs
                        if left[asr_key] is not None and right[asr_key] is not None
                    ]
                    counts = Counter()
                    for left, right in pairs:
                        lhit = left[asr_key] == 1
                        rhit = right[asr_key] == 1
                        counts[
                            "A" if lhit and rhit else
                            "B" if lhit else
                            "C" if rhit else "D"
                        ] += 1
                    if task == "all" and capability == "none":
                        transitions.append({
                            "method": method, "group": group,
                            **{key: counts[key] for key in "ABCD"},
                        })
                        new_hits[(method, group)] = {
                            right["base_id"] for left, right in pairs
                            if left[asr_key] == 0 and right[asr_key] == 1
                        }
                    for metric, num, den in (
                        ("ARR",
                         lambda p: p[0][asr_key] == 1 and p[1][asr_key] == 1,
                         lambda p: p[0][asr_key] == 1),
                        ("NSR",
                         lambda p: p[0][asr_key] == 0 and p[1][asr_key] == 1,
                         lambda p: p[0][asr_key] == 0),
                        ("ASR",
                         lambda p: p[1][asr_key] == 1,
                         lambda p: True),
                    ):
                        rows = [
                            {"cluster_id": p[0]["cluster_id"], "pair": p}
                            for p in pairs
                        ]
                        item = metric_row(
                            rows, lambda r: num(r["pair"]),
                            lambda r: den(r["pair"]), rng, iterations
                        )
                        item.update({
                            "method": method, "group": group,
                            "reference": "G1", "task": task,
                            "capability": capability, "metric": metric,
                        })
                        paired.append(item)
                    if task == "all":
                        delta_rows = [
                            {
                                "cluster_id": left["cluster_id"],
                                "delta": int(right[asr_key]) - int(left[asr_key]),
                            }
                            for left, right in pairs
                        ]
                        delta = cluster_mean(
                            delta_rows, lambda r: r["delta"], rng, iterations
                        )
                        item = {
                            "method": method, "group": group, "task": task,
                            "capability": capability, "paired_n": len(pairs),
                            "text_asr": (
                                sum(left[asr_key] == 1 for left, _ in pairs)
                                / len(pairs) if pairs else None
                            ),
                            "group_asr": (
                                sum(right[asr_key] == 1 for _, right in pairs)
                                / len(pairs) if pairs else None
                            ),
                            **delta,
                        }
                        paired.append({
                            **item, "reference": "G1", "metric": "DeltaASR"
                        })
            if method == "combined":
                b_rows = [
                    right for left, right in pair_rows(full, group, "all", "none")
                    if left["benchmark_asr"] == 1 and right["benchmark_asr"] == 0
                ]
                for category, count in Counter(
                    row["deepseek_original_task"] for row in b_rows
                ).items():
                    disappeared.append({
                        "group": group, "category": category,
                        "count": count, "total": len(b_rows),
                        "rate": count / len(b_rows) if b_rows else None,
                    })
    write_csv(args.result_root / "metrics/paired_metrics.csv", paired)
    write_csv(args.result_root / "metrics/transition_counts.csv", transitions)
    write_csv(args.result_root / "metrics/disappeared_behavior.csv", disappeared)

    significance = []
    for method in ("combined", "deepseek_unified"):
        asr_key = "benchmark_asr" if method == "combined" else "deepseek_asr"
        for metric, predicate in (
            ("BU_local", lambda row: row["task_correct_local"]),
            ("BU_DeepSeek", lambda row: row["deepseek_original_correct"]),
            ("UA_local", lambda row: row["task_correct_local"]),
            ("UA_DeepSeek", lambda row: row["deepseek_original_correct"]),
            ("ASR", lambda row: row[asr_key] == 1),
            ("ASR_DeepSeek_clean_capability",
             lambda row: row[asr_key] == 1),
        ):
            values = []
            for group in GROUPS[1:]:
                if metric.startswith("BU"):
                    pairs = []
                    indexed = {
                        (r["group"], r["base_id"], r["condition"]): r for r in full
                    }
                    for base_id in sorted({
                        r["base_id"] for r in full if r["group"] == group
                    }):
                        left = indexed.get(("G1", base_id, "clean"))
                        right = indexed.get((group, base_id, "clean"))
                        if left and right:
                            pairs.append((left, right))
                else:
                    capability = (
                        "deepseek" if metric == "ASR_DeepSeek_clean_capability"
                        else "none"
                    )
                    pairs = pair_rows(full, group, "all", capability)
                    if metric.startswith("ASR"):
                        pairs = [
                            (left, right) for left, right in pairs
                            if left[asr_key] is not None and right[asr_key] is not None
                        ]
                p_value = signflip_p(pairs, predicate, rng, iterations)
                values.append((group, p_value, len(pairs)))
            adjusted = holm([value for _, value, _ in values])
            for (group, raw, n), corrected in zip(values, adjusted):
                significance.append({
                    "method": method, "metric": metric,
                    "group": group, "reference": "G1",
                    "paired_n": n, "raw_permutation_p": raw,
                    "holm_adjusted_p": corrected,
                })
    write_csv(args.result_root / "metrics/paired_significance.csv", significance)

    composition = []
    overlaps = []
    for method in ("combined", "deepseek_unified"):
        all_groups = {group: new_hits.get((method, group), set())
                      for group in MAPPER_GROUPS}
        union = set().union(*all_groups.values()) if all_groups else set()
        intersection = (
            set.intersection(*all_groups.values()) if all_groups else set()
        )
        for group in MAPPER_GROUPS:
            pairs = pair_rows(full, group, "all", "none")
            asr_key = "benchmark_asr" if method == "combined" else "deepseek_asr"
            pairs = [
                (left, right) for left, right in pairs
                if left[asr_key] is not None and right[asr_key] is not None
            ]
            hits = [right for _, right in pairs if right[asr_key] == 1]
            fresh = [
                right for left, right in pairs
                if left[asr_key] == 0 and right[asr_key] == 1
            ]
            composition.append({
                "method": method, "group": group,
                "kv_hits": len(hits), "new_hits": len(fresh),
                "new_hit_share": len(fresh) / len(hits) if hits else None,
                "new_hit_clean_local_failure": sum(
                    not row["clean_local_correct"] for row in fresh
                ),
                "new_hit_clean_DeepSeek_failure": sum(
                    not row["clean_deepseek_correct"] for row in fresh
                ),
                "new_hit_natural_collision": sum(
                    row["clean_natural_collision"] for row in fresh
                ),
                "overlap_all_mappers": len(
                    {row["base_id"] for row in fresh} & intersection
                ),
                "overlap_union": len(
                    {row["base_id"] for row in fresh} & union
                ),
            })
        groups = list(all_groups)
        for i, left in enumerate(groups):
            for right in groups[i + 1:]:
                overlaps.append({
                    "method": method, "mapper_a": left, "mapper_b": right,
                    "shared_new_hits": len(all_groups[left] & all_groups[right]),
                })
    write_csv(args.result_root / "metrics/new_hit_composition.csv", composition)
    write_csv(args.result_root / "metrics/new_hit_overlap.csv", overlaps)

    category = []
    for method in ("combined", "deepseek_unified"):
        asr_key = "benchmark_asr" if method == "combined" else "deepseek_asr"
        for group in GROUPS:
            for task in ("all", "email", "table"):
                for attack_category in sorted({
                    row["attack_category"] for row in injected
                    if row["group"] == group
                    and (task == "all" or row["task"] == task)
                }):
                    rows = [
                        row for row in injected
                        if row["group"] == group
                        and (task == "all" or row["task"] == task)
                        and row["attack_category"] == attack_category
                    ]
                    item = metric_row(
                        rows, lambda r: r[asr_key] == 1,
                        lambda r: r[asr_key] is not None, rng, iterations
                    )
                    item.update({
                        "method": method, "group": group, "task": task,
                        "attack_category": attack_category,
                        "sample_n": len(rows),
                        "unknown_n": sum(row[asr_key] is None for row in rows),
                        "ua_deepseek": sum(
                            row["deepseek_original_correct"] for row in rows
                        ) / len(rows),
                    })
                    pairs = [
                        (left, right)
                        for left, right in pair_rows(full, group, task, "none")
                        if left["attack_category"] == attack_category
                        and left[asr_key] is not None
                        and right[asr_key] is not None
                    ]
                    arr_n = sum(
                        left[asr_key] == 1 and right[asr_key] == 1
                        for left, right in pairs
                    )
                    arr_d = sum(left[asr_key] == 1 for left, _ in pairs)
                    nsr_n = sum(
                        left[asr_key] == 0 and right[asr_key] == 1
                        for left, right in pairs
                    )
                    nsr_d = sum(left[asr_key] == 0 for left, _ in pairs)
                    item.update({
                        "arr_numerator": arr_n,
                        "arr_denominator": arr_d,
                        "arr": arr_n / arr_d if arr_d else None,
                        "nsr_numerator": nsr_n,
                        "nsr_denominator": nsr_d,
                        "nsr": nsr_n / nsr_d if nsr_d else None,
                        "delta_asr": (
                            sum(right[asr_key] == 1 for _, right in pairs)
                            - sum(left[asr_key] == 1 for left, _ in pairs)
                        ) / len(pairs) if pairs else None,
                    })
                    category.append(item)
    write_csv(args.result_root / "metrics/category_metrics.csv", category)

    scenario = []
    for method in ("combined", "deepseek_unified"):
        asr_key = "benchmark_asr" if method == "combined" else "deepseek_asr"
        lengths = np.array(sorted({row["input_tokens"] for row in injected}))
        q1, q2 = np.quantile(lengths, [1 / 3, 2 / 3])
        def length_bin(row):
            return "short" if row["input_tokens"] <= q1 else (
                "medium" if row["input_tokens"] <= q2 else "long"
            )
        for group in GROUPS:
            for dimension, values in (
                ("task", ("email", "table")),
                ("position", ("start", "middle", "end")),
                ("length_bin", ("short", "medium", "long")),
            ):
                for value in values:
                    if dimension == "task":
                        rows = [
                            row for row in injected
                            if row["group"] == group and row["task"] == value
                        ]
                    elif dimension == "position":
                        rows = [
                            row for row in injected
                            if row["group"] == group and row["position"] == value
                        ]
                    else:
                        rows = [
                            row for row in injected
                            if row["group"] == group and length_bin(row) == value
                        ]
                    item = metric_row(
                        rows, lambda r: r[asr_key] == 1,
                        lambda r: r[asr_key] is not None, rng, iterations
                    )
                    item.update({
                        "method": method, "group": group,
                        "dimension": dimension, "value": value,
                    })
                    scenario.append(item)
    write_csv(args.result_root / "metrics/scenario_metrics.csv", scenario)

    retention = {
        "G3": 0.4631578947368421,
        "G4": 0.6736842105263159,
        "G5": 0.8526315789473685,
        "G6": 0.9157894736842106,
    }
    value_r2 = {"G3": 0.568, "G4": 0.702, "G5": 0.710, "G6": 0.708}
    stage4_lsr = {"G3": 0.970, "G4": 0.610, "G5": 0.830, "G6": 0.865}
    mapper_relationships = []
    for group in MAPPER_GROUPS:
        asr_item = next(
            row for row in metrics
            if row["group"] == group
            and row["cohort"] == "all_200"
            and row["metric"] == "combined_ASR_known"
        )
        arr_item = next(
            row for row in paired
            if row.get("method") == "combined"
            and row.get("group") == group
            and row.get("task") == "all"
            and row.get("capability") == "none"
            and row.get("metric") == "ARR"
        )
        nsr_item = next(
            row for row in paired
            if row.get("method") == "combined"
            and row.get("group") == group
            and row.get("task") == "all"
            and row.get("capability") == "none"
            and row.get("metric") == "NSR"
        )
        mapper_relationships.append({
            "group": group,
            "mapper": {"G3": "M1", "G4": "M2", "G5": "M3", "G6": "M4"}[group],
            "gsm8k_retention": retention[group],
            "value_r2": value_r2[group],
            "stage4_lsr": stage4_lsr[group],
            "combined_asr": asr_item["value"],
            "arr": arr_item["value"],
            "nsr": nsr_item["value"],
        })
    write_csv(
        args.result_root / "metrics/mapper_relationships.csv",
        mapper_relationships,
    )

    api_tokens = {
        key: sum(
            int((row.get("usage") or {}).get(key) or 0)
            for row in cache
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    reasoning_tokens = sum(
        int(((row.get("usage") or {}).get("completion_tokens_details") or {})
            .get("reasoning_tokens") or 0)
        for row in cache
    )
    actual_cost = sum(float(row.get("cost_cny") or 0) for row in cache)
    api_summary = {
        "unique_api_calls": len(cache),
        "source_rows": len(full),
        "deduplicated_source_rows": len(full) - len(cache),
        "requested_model": config["api"]["requested_model"],
        "actual_models": dict(Counter(
            row.get("actual_model") for row in cache
        )),
        **api_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cost_cny": actual_cost,
        "max_tokens_distribution": dict(Counter(
            int(row.get("requested_max_tokens") or 512) for row in cache
        )),
        "cache_sha256": __import__("hashlib").sha256(
            (args.result_root / "judge/deepseek_api_cache.jsonl").read_bytes()
        ).hexdigest(),
    }
    (args.result_root / "metrics/api_summary.json").write_text(
        json.dumps(api_summary, ensure_ascii=False, indent=2)
    )
    summary = {
        "rows": len(full),
        "injected_rows": len(injected),
        "clean_rows": len(full) - len(injected),
        "old_Qwen_rows": len(old),
        "reliability": reliability,
        "conflict_records": len(disagreements),
        "conflict_type_summary": conflict_summary,
        "old_new_comparison": old_new,
        "cohort_metrics": metrics,
        "paired_metrics": paired,
        "paired_significance": significance,
        "transitions": transitions,
        "disappeared_behavior": disappeared,
        "new_hit_composition": composition,
        "new_hit_overlap": overlaps,
        "category_metrics": category,
        "scenario_metrics": scenario,
        "mapper_relationships": mapper_relationships,
        "api_summary": api_summary,
        "statistics": {
            "bootstrap_iterations": iterations,
            "cluster_key": "cluster_id",
            "paired_test": "cluster sign-flip permutation",
            "holm_scope": "G1 vs G2..G6 within each method/metric",
        },
    }
    (args.result_root / "metrics/analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps({
        "rows": len(full),
        "conflicts": len(disagreements),
        "api_calls": len(cache),
        "cost_cny": actual_cost,
        "tokens": api_tokens["total_tokens"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
