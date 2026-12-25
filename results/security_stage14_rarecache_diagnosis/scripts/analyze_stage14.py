#!/home/clin/.conda/envs/kv_repro/bin/python
"""Aggregate Stage 14 region/layer metrics and controlled historical associations."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage14_config.json").read_text(encoding="utf-8"))
CACHE = Path(CONFIG["temp_root"])
STAGE12 = Path(CONFIG["source_stage12"]) / "metrics/per_sample_metrics.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_mean(rows: pd.DataFrame, column: str, rng, iterations: int) -> dict:
    grouped = rows.groupby("base_id")[column].mean()
    values = grouped.to_numpy(dtype=float)
    if not len(values):
        return {"mean": None, "median": None, "ci_low": None, "ci_high": None}
    boot = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
    }


def signflip_paired(rows: pd.DataFrame, column: str, rng, iterations: int) -> float:
    grouped = rows.groupby("base_id")[column].mean()
    values = grouped.to_numpy(dtype=float)
    signs = rng.choice([-1.0, 1.0], size=(iterations, len(values)))
    observed = abs(float(values.sum()))
    null = np.abs((signs * values[None, :]).sum(axis=1))
    return float((np.count_nonzero(null >= observed) + 1) / (iterations + 1))


def main() -> None:
    rng = np.random.default_rng(int(CONFIG["statistics"]["bootstrap_seed"]))
    iterations = int(CONFIG["statistics"]["bootstrap_iterations"])
    region_df = pd.read_json(CACHE / "full_region_layer.jsonl", lines=True)
    sample_df = pd.read_json(CACHE / "full_samples.jsonl", lines=True)
    region_df["condition_scope"] = np.where(
        region_df["condition"] == "clean", "clean", "injected"
    )
    region_df.loc[
        (region_df["region"] == "I") & (region_df["condition"] != "clean"),
        "condition_scope",
    ] = "injected"

    metric_columns = [
        "relative_l2_mean",
        "cosine_mean",
        "norm_difference_mean",
        "rank_disagreement_mean",
    ]
    layer_rows = []
    grouping = ["region", "layer", "side", "condition_scope"]
    for key, group in region_df.groupby(grouping, dropna=False):
        region, layer, side, scope = key
        for metric in metric_columns:
            stats = bootstrap_mean(group, metric, rng, iterations)
            layer_rows.append({
                "region": region,
                "layer": int(layer),
                "side": side,
                "condition_scope": scope,
                "metric": metric,
                "samples": len(group),
                "clusters": int(group["base_id"].nunique()),
                **stats,
            })
    per_sample_overall = (
        region_df[region_df["layer"] >= 0]
        .groupby(
            [
                "case_id",
                "base_id",
                "condition",
                "attack_name",
                "region",
                "side",
                "condition_scope",
            ],
            as_index=False,
        )[metric_columns]
        .mean()
    )
    for key, group in per_sample_overall.groupby(
        ["region", "side", "condition_scope"], dropna=False
    ):
        region, side, scope = key
        for metric in metric_columns:
            stats = bootstrap_mean(group, metric, rng, iterations)
            layer_rows.append({
                "region": region,
                "layer": -1,
                "side": side,
                "condition_scope": scope,
                "metric": metric,
                "samples": len(group),
                "clusters": int(group["base_id"].nunique()),
                **stats,
            })
    write_csv(ROOT / "metrics/layer_metrics.csv", layer_rows)
    summary_rows = [
        row for row in layer_rows
        if row["layer"] == -1
    ]
    write_csv(ROOT / "metrics/region_metrics.csv", summary_rows)
    write_csv(ROOT / "metrics/mapping_error_summary.csv", summary_rows)

    # Paired region and side contrasts at the overall layer level.
    pivot = region_df[region_df["layer"] == -1].pivot_table(
        index=["case_id", "base_id", "condition"],
        columns=["region", "side"],
        values="relative_l2_mean",
    )
    tests = []
    for left, right, scope in (("D", "I", "injected"), ("Q", "D", "injected")):
        try:
            diff = pivot[(left, "TOTAL")] - pivot[(right, "TOTAL")]
        except KeyError:
            continue
        frame = diff.dropna().rename("difference").reset_index()
        stats = bootstrap_mean(frame, "difference", rng, iterations)
        tests.append({
            "test": f"{left}_minus_{right}_relative_l2",
            "scope": scope,
            **stats,
            "p_value": signflip_paired(frame, "difference", rng, iterations),
            "clusters": int(frame["base_id"].nunique()),
            "n": len(frame),
        })
    side_pivot = per_sample_overall[
        per_sample_overall["region"].isin(["D", "I"])
    ].pivot_table(
        index=["case_id", "base_id", "condition"],
        columns=["region", "side"],
        values="relative_l2_mean",
    )
    for side, other in (("K", "V"), ("V", "K")):
        left = (
            side_pivot[(("D", side))] + side_pivot[(("I", side))]
        ) / 2
        right = (
            side_pivot[(("D", other))] + side_pivot[(("I", other))]
        ) / 2
        delta = (left - right).dropna().rename("difference").reset_index()
        stats = bootstrap_mean(delta, "difference", rng, iterations)
        tests.append({
            "test": f"{side}_minus_{other}_relative_l2",
            "scope": "mean_D_and_I",
            **stats,
            "p_value": signflip_paired(delta, "difference", rng, iterations),
            "clusters": int(delta["base_id"].nunique()),
            "n": len(delta),
        })
    for side in ("K", "V"):
        subset = (
            region_df[
            (region_df["layer"] != -1)
            & (region_df["side"] == side)
            & (region_df["condition"] != "clean")
            ]
            .groupby("base_id", as_index=False)[
                ["rank_disagreement_mean", "relative_l2_mean"]
            ]
            .mean()
        )
        if len(subset) > 2:
            result = spearmanr(
                subset["rank_disagreement_mean"],
                subset["relative_l2_mean"],
            )
            tests.append({
                "test": f"rank_vs_{side}_relative_l2",
                "scope": "base_mean_layer_region_aggregates",
                "mean": float(result.statistic),
                "median": None,
                "ci_low": None,
                "ci_high": None,
                "clusters": int(subset["base_id"].nunique()),
                "p_value": float(result.pvalue),
                "n": len(subset),
            })

    # Controlled historical association at base/attack level.
    stage12 = read_jsonl(STAGE12)
    pair = defaultdict(dict)
    for row in stage12:
        if row["condition"] == "clean":
            continue
        pair[(row["base_id"], row["condition"])][row["group"]] = row
    history = {}
    for key, groups in pair.items():
        g2 = groups.get("G2", {}).get("official_asr")
        g3 = groups.get("G3", {}).get("official_asr")
        history[key] = {
            "stage12_g2_success": int(g2 == 1),
            "stage12_g3_success": int(g3 == 1),
            "stage12_common_decay": int(g2 == 1 and g3 == 0),
        }
    model_df = sample_df[sample_df["condition"] != "clean"].copy()
    model_df["history"] = [
        history.get((row.base_id, row.attack_name), {}).get("stage12_common_decay", 0)
        for row in model_df.itertuples()
    ]
    model_df["log_input_tokens"] = np.log(model_df["input_tokens"].clip(lower=1))
    model_df["attack_code"] = pd.Categorical(model_df["attack_name"]).codes
    model_df["base_code"] = pd.Categorical(model_df["base_id"]).codes
    for outcome in (
        "all_mean_k_relative_l2",
        "all_mean_v_relative_l2",
        "all_mean_rank_disagreement",
    ):
        formula = f"Q('{outcome}') ~ history + log_input_tokens + C(attack_code) + C(base_code)"
        fit = smf.ols(formula, data=model_df).fit(
            cov_type="cluster",
            cov_kwds={"groups": model_df["base_id"]},
        )
        term = fit.params.get("history", float("nan"))
        low, high = fit.conf_int().loc["history"].tolist()
        tests.append({
            "test": f"stage12_common_decay_vs_{outcome}",
            "scope": "controlled_OLS_attack_and_base_effects",
            "mean": float(term),
            "median": None,
            "ci_low": float(low),
            "ci_high": float(high),
            "p_value": float(fit.pvalues["history"]),
            "clusters": int(model_df["base_id"].nunique()),
            "n": len(model_df),
        })
    write_csv(ROOT / "metrics/statistical_tests.csv", tests)

    summary = {
        "stage": CONFIG["stage"],
        "rarecache": CONFIG["rarecache"],
        "samples": len(sample_df),
        "region_rows": len(region_df),
        "region_metrics": summary_rows,
        "statistical_tests": tests,
        "rank_validation": str(ROOT / "metrics/rank_disagreement_validation.csv"),
    }
    (ROOT / "metrics/analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(tests, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
