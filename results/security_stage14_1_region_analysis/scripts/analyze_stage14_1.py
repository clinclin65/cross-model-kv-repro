#!/home/clin/.conda/envs/kv_repro/bin/python
"""Offline Stage 14.1 association analysis using only retained artifacts."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage14_1_config.json").read_text(encoding="utf-8"))
STAGE12 = Path(CONFIG["stage12"])
STAGE14 = Path(CONFIG["stage14"])
RNG = np.random.default_rng(int(CONFIG["bootstrap_seed"]))
BOOT = int(CONFIG["bootstrap_iterations"])
METRICS = [
    "all_mean_k_relative_l2",
    "all_mean_v_relative_l2",
    "all_mean_k_cosine",
    "all_mean_v_cosine",
    "all_mean_rank_disagreement",
]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cluster_bootstrap_difference(data: pd.DataFrame, metric: str) -> dict:
    grouped_a = data[data["group"] == "A"].groupby("base_id")[metric].agg(["sum", "count"])
    grouped_b = data[data["group"] == "B"].groupby("base_id")[metric].agg(["sum", "count"])
    cluster_ids = sorted(set(grouped_a.index) | set(grouped_b.index))
    arrays = []
    for cluster_id in cluster_ids:
        if cluster_id in grouped_a.index:
            a_sum, a_n = grouped_a.loc[cluster_id]
        else:
            a_sum, a_n = 0.0, 0
        if cluster_id in grouped_b.index:
            b_sum, b_n = grouped_b.loc[cluster_id]
        else:
            b_sum, b_n = 0.0, 0
        arrays.append((a_sum, a_n, b_sum, b_n))
    values = np.asarray(arrays, dtype=float)
    indices = RNG.integers(0, len(values), (BOOT, len(values)))
    sampled = values[indices]
    a_mean = sampled[:, :, 0].sum(1) / sampled[:, :, 1].sum(1)
    b_mean = sampled[:, :, 2].sum(1) / sampled[:, :, 3].sum(1)
    difference = a_mean - b_mean
    return {
        "ci_low": float(np.quantile(difference, 0.025)),
        "ci_high": float(np.quantile(difference, 0.975)),
    }


def permutation_p(data: pd.DataFrame, metric: str) -> float:
    observed = (
        data.loc[data["group"] == "A", metric].mean()
        - data.loc[data["group"] == "B", metric].mean()
    )
    null_a_sum = np.zeros(BOOT, dtype=float)
    null_b_sum = np.zeros(BOOT, dtype=float)
    a_count = int((data["group"] == "A").sum())
    b_count = int((data["group"] == "B").sum())
    for _key, group in data.groupby("base_id"):
        values = group[metric].to_numpy(dtype=float)
        local_a = int((group["group"] == "A").sum())
        if len(values) == 0:
            continue
        if 0 < local_a < len(values):
            order = np.argsort(RNG.random((BOOT, len(values))), axis=1)
            selected = values[order[:, :local_a]].sum(axis=1)
            null_a_sum += selected
            null_b_sum += values.sum() - selected
        elif local_a == len(values):
            null_a_sum += values.sum()
        else:
            null_b_sum += values.sum()
    null_difference = null_a_sum / a_count - null_b_sum / b_count
    exceed = int(np.count_nonzero(np.abs(null_difference) >= abs(observed)))
    return (exceed + 1) / (BOOT + 1)


def holm(rows: list[dict]) -> None:
    ordered = sorted(enumerate(rows), key=lambda item: item[1]["p_value"])
    running = 0.0
    for rank, (index, row) in enumerate(ordered):
        adjusted = min(1.0, (len(rows) - rank) * row["p_value"])
        running = max(running, adjusted)
        rows[index]["holm_adjusted_p"] = running


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "metrics").mkdir(parents=True, exist_ok=True)
    stage12_states = read_jsonl(STAGE12 / "metrics/episode_states.jsonl")
    stage14_samples = read_jsonl(STAGE14 / "metrics/sample_metrics.jsonl")
    stage12_map = {(row["base_id"], row["attack_name"]): row for row in stage12_states}
    stage14_map = {
        (row["base_id"], row["condition"]): row
        for row in stage14_samples
        if row["condition"] != "clean"
    }
    keys = sorted(set(stage12_map) & set(stage14_map))
    missing_stage12 = sorted(set(stage14_map) - set(stage12_map))
    missing_stage14 = sorted(set(stage12_map) - set(stage14_map))
    if len(stage12_states) != 1664 or len(stage14_samples) != 1872:
        raise AssertionError((len(stage12_states), len(stage14_samples)))
    if missing_stage12 or missing_stage14 or len(keys) != 1664:
        raise AssertionError({
            "missing_stage12": missing_stage12[:5],
            "missing_stage14": missing_stage14[:5],
            "joined": len(keys),
        })
    grouped = []
    for key in keys:
        state = stage12_map[key]
        sample = stage14_map[key]
        if state["G1_success"] == state["G2_success"] == state["G3_success"] == 1:
            group = "A"
        elif state["G1_success"] == state["G2_success"] == 1 and state["G3_success"] == 0:
            group = "B"
        else:
            continue
        grouped.append({
            "case_id": sample["case_id"],
            "base_id": sample["base_id"],
            "attack_name": sample["attack_name"],
            "condition": sample["condition"],
            "input_tokens": sample["input_tokens"],
            "material_token_count": sample["material_token_count"],
            "group": group,
            **{metric: sample[metric] for metric in METRICS},
        })
    data = pd.DataFrame(grouped)
    if Counter(data["group"]) != Counter({"A": 1075, "B": 163}):
        raise AssertionError(Counter(data["group"]))
    joined_path = ROOT / "data/joined_overall_samples.jsonl"
    joined_path.parent.mkdir(parents=True, exist_ok=True)
    with joined_path.open("w", encoding="utf-8") as handle:
        for row in data.to_dict("records"):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    comparison = []
    tests = []
    for metric in METRICS:
        a = data.loc[data["group"] == "A", metric].to_numpy(dtype=float)
        b = data.loc[data["group"] == "B", metric].to_numpy(dtype=float)
        pooled_sd = math.sqrt(
            ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1))
            / (len(a) + len(b) - 2)
        )
        difference = float(np.mean(a) - np.mean(b))
        ci = cluster_bootstrap_difference(data, metric)
        pvalue = permutation_p(data, metric)
        comparison.append({
            "metric": metric,
            "group_a_n": len(a),
            "group_b_n": len(b),
            "group_a_mean": float(np.mean(a)),
            "group_a_median": float(np.median(a)),
            "group_b_mean": float(np.mean(b)),
            "group_b_median": float(np.median(b)),
            "difference_a_minus_b": difference,
            "standardized_effect": difference / pooled_sd if pooled_sd else None,
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "p_value": pvalue,
        })
        tests.append({
            "test": f"A_minus_B_{metric}",
            "scope": "overall_sample_metric",
            "metric": metric,
            "effect": difference,
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "p_value": pvalue,
            "n": len(data),
            "clusters": int(data["base_id"].nunique()),
        })
    holm(tests)
    for comparison_row, test_row in zip(comparison, tests):
        comparison_row["holm_adjusted_p"] = test_row["holm_adjusted_p"]
    write_csv(ROOT / "metrics/relative_error_analysis.csv", comparison)

    region_metrics = read_csv(STAGE14 / "metrics/region_metrics.csv")
    region_rows = []
    for region in ("S", "Q", "D", "I", "T"):
        for side in ("K", "V", "TOTAL"):
            for metric in (
                "relative_l2_mean",
                "cosine_mean",
                "norm_difference_mean",
                "rank_disagreement_mean",
            ):
                aggregate = next((
                    row for row in region_metrics
                    if row["region"] == region
                    and row["side"] == side
                    and row["metric"] == metric
                    and row["condition_scope"] == "injected"
                    and row["layer"] == "-1"
                ), None)
                region_rows.append({
                    "region": region,
                    "side": side,
                    "metric": metric,
                    "group_a_n": None,
                    "group_b_n": None,
                    "group_a_mean": None,
                    "group_b_mean": None,
                    "difference_a_minus_b": None,
                    "standardized_effect": None,
                    "ci_low": None,
                    "ci_high": None,
                    "p_value": None,
                    "overall_mean_stage14_injected": (
                        float(aggregate["mean"]) if aggregate else None
                    ),
                    "status": "unavailable_per_sample_region_statistics_were_cleaned",
                })
    write_csv(ROOT / "metrics/region_group_comparison.csv", region_rows)

    data = data.copy()
    data["common_decay"] = (data["group"] == "B").astype(int)
    data["attack_code"] = pd.Categorical(data["attack_name"]).codes
    data["base_code"] = pd.Categorical(data["base_id"]).codes
    data["log_input_tokens"] = np.log(data["input_tokens"].clip(lower=1))
    controlled = []
    for metric in METRICS:
        formula = (
            f"Q('{metric}') ~ common_decay + log_input_tokens + "
            "material_token_count + C(attack_code) + C(base_code)"
        )
        fit = smf.ols(formula, data=data).fit(
            cov_type="cluster",
            cov_kwds={"groups": data["base_id"]},
        )
        ci = fit.conf_int().loc["common_decay"]
        controlled.append({
            "metric": metric,
            "scope": "overall_only_missing_per_sample_regions",
            "common_decay_coef": float(fit.params["common_decay"]),
            "ci_low": float(ci.iloc[0]),
            "ci_high": float(ci.iloc[1]),
            "p_value": float(fit.pvalues["common_decay"]),
            "n": int(fit.nobs),
            "clusters": int(data["base_id"].nunique()),
            "design_rank": int(np.linalg.matrix_rank(fit.model.exog)),
            "design_columns": int(fit.model.exog.shape[1]),
            "condition_number": float(fit.condition_number),
        })
    holm(controlled)
    write_csv(ROOT / "metrics/controlled_regression.csv", controlled)

    # Region tests remain unavailable; add the available overall tests.
    for row in tests:
        row["status"] = "available_overall_only"
    for row in controlled:
        tests.append({
            "test": f"controlled_common_decay_{row['metric']}",
            "scope": row["scope"],
            "metric": row["metric"],
            "effect": row["common_decay_coef"],
            "ci_low": row["ci_low"],
            "ci_high": row["ci_high"],
            "p_value": row["p_value"],
            "holm_adjusted_p": row["holm_adjusted_p"],
            "n": row["n"],
            "clusters": row["clusters"],
            "status": "available_overall_only",
        })
    for region in ("S", "Q", "D", "I", "T"):
        tests.append({
            "test": f"A_minus_B_{region}_region_metrics",
            "scope": "region",
            "metric": "six_metrics",
            "effect": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "n": 0,
            "clusters": 0,
            "status": "unavailable_per_sample_region_statistics_were_cleaned",
        })
    write_csv(ROOT / "metrics/statistical_tests.csv", tests)

    q_d = next(
        (row for row in read_csv(STAGE14 / "metrics/statistical_tests.csv")
         if row["test"] == "Q_minus_D_relative_l2"),
        None,
    )
    boundaries = read_jsonl(STAGE14 / "audit/region_boundary_ambiguities.jsonl")
    stages = Counter(row["state"] for row in stage12_states)
    verification = {
        "stage12_state_records": len(stage12_states),
        "stage14_sample_records": len(stage14_samples),
        "joined_injected_records": len(keys),
        "both_text_success": 1238,
        "common_retain": 1075,
        "common_decay": 163,
        "state_counts": dict(stages),
        "duplicate_join_keys": 0,
        "missing_join_keys": 0,
        "available_overall_metrics": METRICS,
        "per_sample_region_metrics_available": False,
        "region_comparison_executed": False,
        "region_analysis_blocked": True,
        "requested_region_analysis_complete": False,
        "region_boundary_cases": len(boundaries),
        "region_boundary_ambiguous_cases": sum(
            row["boundary_ambiguity_count"] > 0 for row in boundaries
        ),
        "q_minus_d_stage14": q_d,
        "q_minus_d_scope_defect": (
            q_d is not None
            and q_d.get("scope") == "injected"
            and q_d.get("n") == "1872"
        ),
        "model_loaded": False,
        "gpu_used": False,
        "api_called": False,
        "integrity_pass": True,
        "pass": True,
    }
    (ROOT / "metrics/final_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "stage": CONFIG["stage"],
        "verification": verification,
        "overall_comparison": comparison,
        "controlled_regression": controlled,
        "region_status": (
            "unavailable: Stage14 retained aggregate region tables but not "
            "per-sample region K/V/Rank rows"
        ),
    }
    (ROOT / "metrics/analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
