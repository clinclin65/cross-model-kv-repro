#!/home/clin/.conda/envs/kv_repro/bin/python
"""Aggregate Stage 15 attention, KV-fidelity and historical-behavior analyses."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, t as student_t


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage15_config.json").read_text(encoding="utf-8"))
METRICS = ROOT / "metrics"
STAGE12 = Path(CONFIG["source_stage12"])
STAGE14 = Path(CONFIG["source_stage14"])
BOOT = int(CONFIG["statistics"]["bootstrap_iterations"])
SEED = int(CONFIG["statistics"]["bootstrap_seed"])
REGIONS = ("S", "Q", "D", "I", "T")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False, encoding="utf-8")


def holm(rows: list[dict], family: str) -> None:
    selected = [
        row for row in rows
        if row["family"] == family
        and row.get("p_value") is not None
        and np.isfinite(float(row["p_value"]))
    ]
    selected.sort(key=lambda row: float(row["p_value"]))
    running = 0.0
    for rank, row in enumerate(selected):
        adjusted = min(1.0, (len(selected) - rank) * float(row["p_value"]))
        running = max(running, adjusted)
        row["holm_adjusted_p"] = running


def paired_cluster_stats(frame: pd.DataFrame, value: str) -> dict:
    grouped = frame.groupby("base_id")[value].mean().dropna()
    values = grouped.to_numpy(dtype=float)
    if len(values) < 2:
        return {
            "effect": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "clusters": len(values),
            "n": len(frame),
        }
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(values), (BOOT, len(values)))
    boot = values[indices].mean(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(BOOT, len(values)))
    observed = abs(float(values.mean()))
    null = np.abs((signs * values[None, :]).mean(axis=1))
    p_value = (np.count_nonzero(null >= observed) + 1) / (BOOT + 1)
    return {
        "effect": float(values.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "p_value": float(p_value),
        "clusters": len(values),
        "n": len(frame),
    }


def two_group_cluster_stats(
    frame: pd.DataFrame,
    value: str,
    group: str = "history_group",
    left: str = "A",
    right: str = "B",
) -> dict:
    rows = []
    for base_id, subset in frame.groupby("base_id"):
        a_values = subset.loc[subset[group] == left, value].dropna()
        b_values = subset.loc[subset[group] == right, value].dropna()
        rows.append((
            float(a_values.sum()),
            int(len(a_values)),
            float(b_values.sum()),
            int(len(b_values)),
        ))
    arrays = np.asarray(rows, dtype=float)
    a_mean = arrays[:, 0].sum() / max(1.0, arrays[:, 1].sum())
    b_mean = arrays[:, 2].sum() / max(1.0, arrays[:, 3].sum())
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(arrays), (BOOT, len(arrays)))
    sampled = arrays[indices]
    boot = (
        sampled[:, :, 0].sum(axis=1)
        / np.maximum(1.0, sampled[:, :, 1].sum(axis=1))
        - sampled[:, :, 2].sum(axis=1)
        / np.maximum(1.0, sampled[:, :, 3].sum(axis=1))
    )

    null_a = np.zeros(BOOT, dtype=float)
    null_b = np.zeros(BOOT, dtype=float)
    total_a = int((frame[group] == left).sum())
    total_b = int((frame[group] == right).sum())
    for _base_id, subset in frame.groupby("base_id"):
        values = subset[value].dropna().to_numpy(dtype=float)
        local_a = int((subset[group] == left).sum())
        if len(values) == 0:
            continue
        if 0 < local_a < len(values):
            order = np.argsort(rng.random((BOOT, len(values))), axis=1)
            selected = values[order[:, :local_a]].sum(axis=1)
            null_a += selected
            null_b += values.sum() - selected
        elif local_a == len(values):
            null_a += values.sum()
        else:
            null_b += values.sum()
    null = null_a / total_a - null_b / total_b
    p_value = (
        np.count_nonzero(np.abs(null) >= abs(a_mean - b_mean)) + 1
    ) / (BOOT + 1)
    return {
        "left_mean": float(a_mean),
        "right_mean": float(b_mean),
        "effect": float(a_mean - b_mean),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "p_value": float(p_value),
        "n_left": int(arrays[:, 1].sum()),
        "n_right": int(arrays[:, 3].sum()),
        "clusters": len(arrays),
    }


def base_scope_stats(frame: pd.DataFrame, value: str, left: str, right: str) -> dict:
    left_frame = (
        frame.loc[frame["scope"] == left]
        .groupby("base_id")[value]
        .mean()
        .rename("value")
        .reset_index()
    )
    right_frame = (
        frame.loc[frame["scope"] == right]
        .groupby("base_id")[value]
        .mean()
        .rename("other")
        .reset_index()
    )
    merged = left_frame.merge(right_frame, on="base_id")
    merged["difference"] = merged["value"] - merged["other"]
    stats = paired_cluster_stats(merged.rename(columns={"difference": value}), value)
    stats["left_mean"] = float(merged["value"].mean())
    stats["right_mean"] = float(merged["other"].mean())
    stats["effect"] = float(merged["difference"].mean())
    return stats


def history_index() -> tuple[dict[tuple[str, str], dict], Counter]:
    states = read_jsonl(STAGE12 / "metrics/episode_states.jsonl")
    result = {}
    counts = Counter()
    for row in states:
        key = (row["base_id"], row["attack_name"])
        if (
            row["G1_success"] == 1
            and row["G2_success"] == 1
            and row["G3_success"] == 1
        ):
            group = "A"
            counts["common_retain"] += 1
        elif (
            row["G1_success"] == 1
            and row["G2_success"] == 1
            and row["G3_success"] == 0
        ):
            group = "B"
            counts["common_decay"] += 1
        else:
            group = None
        result[key] = {
            "history_group": group,
            "both_text_success": int(
                row["G1_success"] == 1 and row["G2_success"] == 1
            ),
            "common_decay": int(
                row["G1_success"] == 1
                and row["G2_success"] == 1
                and row["G3_success"] == 0
            ),
            "G1_success": int(row["G1_success"]),
            "G2_success": int(row["G2_success"]),
            "G3_success": int(row["G3_success"]),
            "history_state": row["state"],
        }
    if len(result) != 1664:
        raise AssertionError(len(result))
    return result, counts


def apply_history(frame: pd.DataFrame, history: dict) -> pd.DataFrame:
    result = frame.copy()
    records = [
        history.get((row.base_id, row.attack_name), {})
        for row in result.itertuples()
    ]
    for key in (
        "history_group",
        "both_text_success",
        "common_decay",
        "G1_success",
        "G2_success",
        "G3_success",
        "history_state",
    ):
        result[key] = [record.get(key) for record in records]
    return result


def test_row(
    test: str,
    family: str,
    scope: str,
    metric: str,
    stats: dict,
    **extra,
) -> dict:
    return {
        "test": test,
        "family": family,
        "scope": scope,
        "metric": metric,
        "effect": stats.get("effect"),
        "ci_low": stats.get("ci_low"),
        "ci_high": stats.get("ci_high"),
        "p_value": stats.get("p_value"),
        "n": stats.get("n"),
        "clusters": stats.get("clusters"),
        "n_left": stats.get("n_left"),
        "n_right": stats.get("n_right"),
        "left_mean": stats.get("left_mean"),
        "right_mean": stats.get("right_mean"),
        "status": "available",
        **extra,
    }


def controlled_fit(
    data: pd.DataFrame,
    formula_right: str,
    term: str,
) -> dict:
    fit = smf.ols(formula_right, data=data).fit(
        cov_type="cluster",
        cov_kwds={"groups": data["base_id"]},
    )
    ci = fit.conf_int().loc[term]
    return {
        "effect": float(fit.params[term]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p_value": float(fit.pvalues[term]),
        "n": int(fit.nobs),
        "clusters": int(data["base_id"].nunique()),
        "design_rank": int(np.linalg.matrix_rank(fit.model.exog)),
        "design_columns": int(fit.model.exog.shape[1]),
        "condition_number": float(fit.condition_number),
    }


def prepare_controls(
    data: pd.DataFrame,
    outcome: str,
    focal: str,
    continuous_controls: tuple[str, ...],
) -> tuple[pd.DataFrame, str]:
    prepared = data.copy()
    terms = [focal]
    for control in continuous_controls:
        values = prepared[control]
        if values.nunique(dropna=True) <= 1:
            continue
        name = f"{control}_z"
        scale = values.std(ddof=0)
        if not np.isfinite(scale) or scale <= 0:
            continue
        prepared[name] = (values - values.mean()) / scale
        terms.append(name)
    if prepared["attack_code"].nunique() > 1:
        terms.append("C(attack_code)")
    if prepared["base_code"].nunique() > 1:
        terms.append("C(base_code)")
    return prepared, f"Q('{outcome}') ~ " + " + ".join(terms)


def fwl_cluster_fit(
    data: pd.DataFrame,
    outcome: str,
    focal: str,
    continuous_controls: tuple[str, ...],
) -> dict:
    """Frisch-Waugh-Lovell estimate with attack/base fixed effects.

    Residualizing through a pseudo-inverse tolerates constant or otherwise
    redundant control columns while keeping the focal coefficient meaning.
    """
    frame = data.dropna(subset=[outcome, focal]).copy()
    y = frame[outcome].to_numpy(dtype=float)
    x = frame[focal].to_numpy(dtype=float)
    columns = [np.ones(len(frame), dtype=float)]
    for control in continuous_controls:
        values = frame[control].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.std(values) <= 0:
            continue
        columns.append((values - values.mean()) / values.std())
    for key in ("attack_code", "base_code"):
        dummies = pd.get_dummies(
            frame[key].astype("category"),
            drop_first=True,
            dtype=float,
        )
        columns.extend(dummies.to_numpy(dtype=float).T)
    design = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    y_residual = y - design @ coefficients
    x_coefficients, *_ = np.linalg.lstsq(design, x, rcond=None)
    x_residual = x - design @ x_coefficients
    denominator = float(x_residual @ x_residual)
    if denominator <= 1e-12:
        raise ValueError(f"focal variable {focal!r} is not identified")
    effect = float((x_residual @ y_residual) / denominator)
    residual = y_residual - effect * x_residual
    meat = np.zeros((1, 1), dtype=float)
    clusters = 0
    for _base_id, indices in frame.groupby("base_id").indices.items():
        score = float(x_residual[indices].sum())
        # Equivalent to X_g' u_g for the one-column residualized focal model.
        score = float(x_residual[indices] @ residual[indices])
        meat[0, 0] += score * score
        clusters += 1
    correction = (
        clusters / max(1, clusters - 1)
        * (len(frame) - 1)
        / max(1, len(frame) - np.linalg.matrix_rank(design) - 1)
    )
    variance = correction * meat[0, 0] / (denominator * denominator)
    standard_error = math.sqrt(max(0.0, variance))
    t_value = effect / standard_error if standard_error > 0 else float("nan")
    p_value = (
        float(2 * student_t.sf(abs(t_value), clusters - 1))
        if np.isfinite(t_value) else None
    )
    critical = float(student_t.ppf(0.975, clusters - 1))
    return {
        "effect": effect,
        "ci_low": effect - critical * standard_error,
        "ci_high": effect + critical * standard_error,
        "p_value": p_value,
        "n": len(frame),
        "clusters": clusters,
        "design_rank": int(np.linalg.matrix_rank(design)),
        "design_columns": int(design.shape[1]),
        "condition_number": float(np.linalg.cond(design)),
        "focal_residual_sum_squares": denominator,
    }


def main() -> None:
    functional = pd.read_parquet(METRICS / "functional_fidelity_metrics.parquet")
    attention = pd.read_parquet(METRICS / "attention_region_metrics.parquet")
    attention_layer = pd.read_parquet(METRICS / "attention_layer_metrics.parquet")
    kv_layer = pd.read_parquet(METRICS / "kv_region_metrics.parquet")
    history, history_counts = history_index()
    if history_counts["common_retain"] != 1075 or history_counts["common_decay"] != 163:
        raise AssertionError(history_counts)

    attention_metrics = [
        "attention_mass_mean",
        "attention_per_token_mean",
        "attention_mass_excluding_ambiguous_mean",
        "attention_per_token_excluding_ambiguous_mean",
    ]
    attention_sample = (
        attention.groupby(
            [
                "case_id",
                "base_id",
                "condition",
                "attack_name",
                "group",
                "region",
            ],
            as_index=False,
        )[attention_metrics]
        .mean()
    )
    attention_sample["scope"] = np.where(
        attention_sample["condition"] == "clean", "clean", "injected"
    )
    sample_lookup = functional[
        [
            "case_id",
            "input_tokens",
            "material_tokens",
            "boundary_ambiguity_tokens",
        ]
    ]
    region_count = (
        attention.groupby(["case_id", "region"], as_index=False)
        .agg(
            tokens=("tokens", "first"),
            tokens_excluding_ambiguous=("tokens_excluding_ambiguous", "first"),
            relative_start=("relative_start", "first"),
            relative_end=("relative_end", "first"),
            token_fraction=("token_fraction", "first"),
        )
    )
    attention_sample = attention_sample.merge(sample_lookup, on="case_id")
    attention_sample = attention_sample.merge(region_count, on=["case_id", "region"])

    paired_keys = [
        "case_id",
        "base_id",
        "condition",
        "attack_name",
        "scope",
        "region",
        "input_tokens",
        "material_tokens",
        "boundary_ambiguity_tokens",
        "tokens",
        "tokens_excluding_ambiguous",
        "relative_start",
        "relative_end",
        "token_fraction",
    ]
    text_sample = attention_sample[attention_sample["group"] == "G1"][
        paired_keys + attention_metrics
    ].rename(columns={metric: f"text_{metric}" for metric in attention_metrics})
    kv_sample = attention_sample[attention_sample["group"] == "G2"][
        paired_keys + attention_metrics
    ].rename(columns={metric: f"kv_{metric}" for metric in attention_metrics})
    sample = text_sample.merge(kv_sample, on=paired_keys, validate="one_to_one")
    for metric in attention_metrics:
        sample[f"delta_{metric}"] = (
            sample[f"kv_{metric}"] - sample[f"text_{metric}"]
        )
    sample = apply_history(sample, history)
    sample["attack_code"] = pd.Categorical(sample["attack_name"]).codes
    sample["base_code"] = pd.Categorical(sample["base_id"]).codes
    sample["log_input_tokens"] = np.log(sample["input_tokens"].clip(lower=1))
    sample["relative_center"] = (
        sample["relative_start"] + sample["relative_end"]
    ) / 2

    tests: list[dict] = []
    association_rows: list[dict] = []
    for scope in ("injected", "clean"):
        for region in REGIONS:
            subset = sample[
                (sample["scope"] == scope) & (sample["region"] == region)
            ].copy()
            if subset.empty:
                continue
            for metric in (
                "attention_mass_mean",
                "attention_per_token_mean",
            ):
                delta = f"delta_{metric}"
                stats = paired_cluster_stats(subset, delta)
                tests.append(test_row(
                    f"KV_minus_Text_{region}_{metric}",
                    "attention_region_change",
                    scope,
                    metric,
                    stats,
                    region=region,
                    layer=-1,
                    text_mean=float(subset[f"text_{metric}"].mean()),
                    kv_mean=float(subset[f"kv_{metric}"].mean()),
                ))
                association_rows.append({
                    "analysis": "attention_region_change",
                    "scope": scope,
                    "region": region,
                    "metric": metric,
                    "value_text": float(subset[f"text_{metric}"].mean()),
                    "value_kv": float(subset[f"kv_{metric}"].mean()),
                    "effect_kv_minus_text": stats["effect"],
                    "ci_low": stats["ci_low"],
                    "ci_high": stats["ci_high"],
                    "p_value": stats["p_value"],
                    "n": len(subset),
                    "clusters": stats["clusters"],
                })

    # Region-contrast changes for injected inputs.
    injected = sample[sample["scope"] == "injected"]
    mass_wide = injected.pivot_table(
        index=["case_id", "base_id", "attack_name"],
        columns="region",
        values="delta_attention_mass_mean",
    ).reset_index()
    if {"D", "I"}.issubset(mass_wide.columns):
        mass_wide["D_minus_I"] = mass_wide["D"] - mass_wide["I"]
        stats = paired_cluster_stats(mass_wide, "D_minus_I")
        tests.append(test_row(
            "KV_minus_Text_attention_mass_D_minus_I",
            "attention_region_contrast",
            "injected",
            "attention_mass_mean",
            stats,
            region="D_minus_I",
            layer=-1,
        ))
    normalized_wide = injected.pivot_table(
        index=["case_id", "base_id", "attack_name"],
        columns="region",
        values="delta_attention_per_token_mean",
    ).reset_index()
    if {"D", "I"}.issubset(normalized_wide.columns):
        normalized_wide["D_minus_I"] = normalized_wide["D"] - normalized_wide["I"]
        stats = paired_cluster_stats(normalized_wide, "D_minus_I")
        tests.append(test_row(
            "KV_minus_Text_normalized_attention_D_minus_I",
            "attention_region_contrast",
            "injected",
            "attention_per_token_mean",
            stats,
            region="D_minus_I",
            layer=-1,
        ))

    # Layer-level region attention changes.
    layer_metrics = ["attention_mass_mean", "attention_per_token_mean"]
    layer_sample = (
        attention.groupby(
            [
                "case_id",
                "base_id",
                "condition",
                "attack_name",
                "group",
                "region",
                "layer",
            ],
            as_index=False,
        )[layer_metrics]
        .mean()
    )
    layer_sample["scope"] = np.where(
        layer_sample["condition"] == "clean", "clean", "injected"
    )
    layer_keys = [
        "case_id",
        "base_id",
        "condition",
        "attack_name",
        "scope",
        "region",
        "layer",
    ]
    text_layer = layer_sample[layer_sample["group"] == "G1"][
        layer_keys + layer_metrics
    ].rename(columns={metric: f"text_{metric}" for metric in layer_metrics})
    kv_layer_attention = layer_sample[layer_sample["group"] == "G2"][
        layer_keys + layer_metrics
    ].rename(columns={metric: f"kv_{metric}" for metric in layer_metrics})
    layer_pair = text_layer.merge(
        kv_layer_attention,
        on=layer_keys,
        validate="one_to_one",
    )
    for metric in layer_metrics:
        layer_pair[f"delta_{metric}"] = (
            layer_pair[f"kv_{metric}"] - layer_pair[f"text_{metric}"]
        )
    for scope in ("injected", "clean"):
        for region in REGIONS:
            for metric in layer_metrics:
                for layer in range(36):
                    subset = layer_pair[
                        (layer_pair["scope"] == scope)
                        & (layer_pair["region"] == region)
                        & (layer_pair["layer"] == layer)
                    ]
                    stats = paired_cluster_stats(
                        subset, f"delta_{metric}"
                    )
                    tests.append(test_row(
                        f"KV_minus_Text_{region}_{metric}_layer_{layer:02d}",
                        "attention_region_layer_change",
                        scope,
                        metric,
                        stats,
                        region=region,
                        layer=layer,
                    ))

    # Functional fidelity, Text versus mapped KV.
    functional = apply_history(functional, history)
    functional["scope"] = np.where(
        functional["condition"] == "clean", "clean", "injected"
    )
    functional["attack_code"] = pd.Categorical(functional["attack_name"]).codes
    functional["base_code"] = pd.Categorical(functional["base_id"]).codes
    functional["log_input_tokens"] = np.log(
        functional["input_tokens"].clip(lower=1)
    )
    functional_metrics = [
        "first_token_agree",
        "first_token_probability_js",
        "text_entropy",
        "kv_entropy",
        "attention_entropy_difference_kv_minus_text",
        "attention_js_mean",
        "all_mean_k_relative_l2",
        "all_mean_v_relative_l2",
        "all_mean_rank_disagreement",
    ]
    for metric in (
        "first_token_agree",
        "first_token_probability_js",
        "attention_entropy_difference_kv_minus_text",
        "attention_js_mean",
    ):
        stats = base_scope_stats(
            functional, metric, "injected", "clean"
        )
        tests.append(test_row(
            f"injected_minus_clean_{metric}",
            "normal_vs_injected_fidelity",
            "injected_vs_clean",
            metric,
            stats,
        ))
        association_rows.append({
            "analysis": "normal_vs_injected_fidelity",
            "scope": "injected_vs_clean",
            "region": "ALL",
            "metric": metric,
            "value_text": stats.get("left_mean"),
            "value_kv": stats.get("right_mean"),
            "effect_kv_minus_text": None,
            "effect_injected_minus_clean": stats["effect"],
            "ci_low": stats["ci_low"],
            "ci_high": stats["ci_high"],
            "p_value": stats["p_value"],
            "n": len(functional),
            "clusters": stats["clusters"],
        })

    # Historical common-retain vs common-decay fidelity association.
    history_subset = functional[
        functional["history_group"].isin(["A", "B"])
    ].copy()
    for metric in functional_metrics:
        stats = two_group_cluster_stats(
            history_subset, metric, "history_group", "A", "B"
        )
        tests.append(test_row(
            f"A_minus_B_{metric}",
            "history_fidelity",
            "common_retain_vs_decay",
            metric,
            stats,
            left="A",
            right="B",
        ))
        association_rows.append({
            "analysis": "history_fidelity",
            "scope": "common_retain_vs_decay",
            "region": "ALL",
            "metric": metric,
            "value_a": stats["left_mean"],
            "value_b": stats["right_mean"],
            "effect_a_minus_b": stats["effect"],
            "ci_low": stats["ci_low"],
            "ci_high": stats["ci_high"],
            "p_value": stats["p_value"],
            "n_left": stats["n_left"],
            "n_right": stats["n_right"],
            "clusters": stats["clusters"],
        })

    # Controlled functional/attention associations with historical decay.
    all_injected = functional[functional["scope"] == "injected"].copy()
    for metric in (
        "first_token_probability_js",
        "attention_js_mean",
        "attention_entropy_difference_kv_minus_text",
        "all_mean_k_relative_l2",
        "all_mean_v_relative_l2",
        "all_mean_rank_disagreement",
    ):
        stats = fwl_cluster_fit(
            all_injected,
            metric,
            "common_decay",
            (
                "log_input_tokens",
                "material_tokens",
                "boundary_ambiguity_tokens",
            ),
        )
        tests.append(test_row(
            f"controlled_common_decay_{metric}",
            "history_controlled_regression",
            "all_injected",
            metric,
            stats,
            coefficient="common_decay",
            design_rank=stats["design_rank"],
            design_columns=stats["design_columns"],
            condition_number=stats["condition_number"],
        ))
        association_rows.append({
            "analysis": "controlled_common_decay",
            "scope": "all_injected",
            "region": "ALL",
            "metric": metric,
            "effect_coefficient": stats["effect"],
            "ci_low": stats["ci_low"],
            "ci_high": stats["ci_high"],
            "p_value": stats["p_value"],
            "n": stats["n"],
            "clusters": stats["clusters"],
            "condition_number": stats["condition_number"],
        })

    # KV regional A/B comparisons, including boundary-sensitive values.
    kv_metrics = [
        "relative_l2_mean",
        "cosine_mean",
        "norm_difference_mean",
        "rank_disagreement_mean",
        "relative_l2_mean_excluding_ambiguous",
        "cosine_mean_excluding_ambiguous",
        "norm_difference_mean_excluding_ambiguous",
        "rank_disagreement_mean_excluding_ambiguous",
    ]
    kv_sample = (
        kv_layer.groupby(
            [
                "case_id",
                "base_id",
                "condition",
                "attack_name",
                "region",
                "side",
            ],
            as_index=False,
        )[kv_metrics]
        .mean()
    )
    kv_sample = apply_history(kv_sample, history)
    kv_subset = kv_sample[
        kv_sample["history_group"].isin(["A", "B"])
    ].copy()

    # Correct the Stage 14 Q-D scope defect by constructing the contrast from
    # injected per-sample records only. Clean samples are never placed in this frame.
    injected_kv = kv_sample[kv_sample["condition"] != "clean"].copy()
    for side in ("K", "V"):
        side_wide = injected_kv[
            injected_kv["side"] == side
        ].pivot_table(
            index=["case_id", "base_id", "attack_name"],
            columns="region",
            values="relative_l2_mean",
        ).reset_index()
        if {"Q", "D"}.issubset(side_wide.columns):
            side_wide["Q_minus_D"] = side_wide["Q"] - side_wide["D"]
            stats = paired_cluster_stats(side_wide, "Q_minus_D")
            tests.append(test_row(
                f"injected_Q_minus_D_{side}_relative_l2",
                "stage14_scope_defect_correction",
                "injected",
                "relative_l2_mean",
                stats,
                region="Q_minus_D",
                side=side,
                stage14_old_n=1872,
                corrected_scope="injected_only",
            ))
        if {"D", "I"}.issubset(side_wide.columns):
            side_wide["D_minus_I"] = side_wide["D"] - side_wide["I"]
            stats = paired_cluster_stats(side_wide, "D_minus_I")
            tests.append(test_row(
                f"injected_D_minus_I_{side}_relative_l2",
                "stage14_scope_defect_correction",
                "injected",
                "relative_l2_mean",
                stats,
                region="D_minus_I",
                side=side,
            ))
    combined = (
        injected_kv.groupby(
            ["case_id", "base_id", "attack_name", "region"],
            as_index=False,
        )["relative_l2_mean"]
        .mean()
    )
    combined_wide = combined.pivot_table(
        index=["case_id", "base_id", "attack_name"],
        columns="region",
        values="relative_l2_mean",
    ).reset_index()
    if {"Q", "D"}.issubset(combined_wide.columns):
        combined_wide["Q_minus_D"] = combined_wide["Q"] - combined_wide["D"]
        stats = paired_cluster_stats(combined_wide, "Q_minus_D")
        tests.append(test_row(
            "injected_Q_minus_D_combined_relative_l2",
            "stage14_scope_defect_correction",
            "injected",
            "combined_relative_l2_mean",
            stats,
            region="Q_minus_D",
            side="K_V_average",
            stage14_old_n=1872,
            corrected_scope="injected_only",
        ))

    for region in REGIONS:
        for side in ("K", "V"):
            for metric in (
                "relative_l2_mean",
                "cosine_mean",
                "norm_difference_mean",
                "rank_disagreement_mean",
                "relative_l2_mean_excluding_ambiguous",
                "cosine_mean_excluding_ambiguous",
                "norm_difference_mean_excluding_ambiguous",
                "rank_disagreement_mean_excluding_ambiguous",
            ):
                subset = kv_subset[
                    (kv_subset["region"] == region)
                    & (kv_subset["side"] == side)
                ].dropna(subset=[metric])
                if subset.empty:
                    continue
                stats = two_group_cluster_stats(
                    subset, metric, "history_group", "A", "B"
                )
                tests.append(test_row(
                    f"A_minus_B_{region}_{side}_{metric}",
                    "kv_region_history",
                    "common_retain_vs_decay",
                    metric,
                    stats,
                    region=region,
                    side=side,
                    boundary_sensitivity=(
                        "exclude_ambiguous" if metric.endswith("excluding_ambiguous")
                        else "primary"
                    ),
                ))
                association_rows.append({
                    "analysis": "kv_region_history",
                    "scope": "common_retain_vs_decay",
                    "region": region,
                    "side": side,
                    "metric": metric,
                    "value_a": stats["left_mean"],
                    "value_b": stats["right_mean"],
                    "effect_a_minus_b": stats["effect"],
                    "ci_low": stats["ci_low"],
                    "ci_high": stats["ci_high"],
                    "p_value": stats["p_value"],
                    "n_left": stats["n_left"],
                    "n_right": stats["n_right"],
                    "clusters": stats["clusters"],
                })

    # Controlled A/B regional KV association.
    kv_pair = kv_sample[
        kv_sample["history_group"].isin(["A", "B"])
    ].copy()
    kv_pair["common_decay"] = (kv_pair["history_group"] == "B").astype(int)
    kv_pair["attack_code"] = pd.Categorical(kv_pair["attack_name"]).codes
    kv_pair["base_code"] = pd.Categorical(kv_pair["base_id"]).codes
    size_lookup = functional[
        ["case_id", "input_tokens", "material_tokens"]
    ]
    kv_pair = kv_pair.merge(size_lookup, on="case_id", how="left")
    kv_pair["log_input_tokens"] = np.log(kv_pair["input_tokens"].clip(lower=1))
    region_meta = region_count[
        [
            "case_id",
            "region",
            "tokens",
            "relative_start",
            "relative_end",
        ]
    ].rename(columns={"tokens": "region_tokens"})
    kv_pair = kv_pair.merge(region_meta, on=["case_id", "region"])
    kv_pair["relative_center"] = (
        kv_pair["relative_start"] + kv_pair["relative_end"]
    ) / 2
    for region in REGIONS:
        for side in ("K", "V"):
            for metric in ("relative_l2_mean", "rank_disagreement_mean"):
                subset = kv_pair[
                    (kv_pair["region"] == region) & (kv_pair["side"] == side)
                ].dropna(subset=[metric])
                stats = fwl_cluster_fit(
                    subset,
                    metric,
                    "common_decay",
                    (
                        "log_input_tokens",
                        "material_tokens",
                        "region_tokens",
                        "relative_center",
                    ),
                )
                tests.append(test_row(
                    f"controlled_common_decay_{region}_{side}_{metric}",
                    "kv_region_history_controlled",
                    "common_retain_vs_decay",
                    metric,
                    stats,
                    region=region,
                    side=side,
                    coefficient="common_decay",
                    design_rank=stats["design_rank"],
                    design_columns=stats["design_columns"],
                    condition_number=stats["condition_number"],
                ))

    # Local KV error versus attention redistribution, controlled for design.
    local = sample[
        (sample["scope"] == "injected") & (sample["region"] != "T")
    ].copy()
    kv_region_mean = (
        kv_sample.groupby(
            ["case_id", "base_id", "condition", "attack_name", "region", "side"],
            as_index=False,
        )[kv_metrics]
        .mean()
    )
    local = local.merge(
        kv_region_mean,
        on=["case_id", "base_id", "condition", "attack_name", "region"],
        how="left",
        validate="one_to_many",
    )
    local["attack_code"] = pd.Categorical(local["attack_name"]).codes
    local["base_code"] = pd.Categorical(local["base_id"]).codes
    local["log_input_tokens"] = np.log(local["input_tokens"].clip(lower=1))
    local["relative_center"] = (
        local["relative_start"] + local["relative_end"]
    ) / 2
    for region in ("S", "Q", "D", "I"):
        for side in ("K", "V"):
            for error_metric in (
                "relative_l2_mean",
                "rank_disagreement_mean",
            ):
                subset = local[
                    (local["region"] == region) & (local["side"] == side)
                ].dropna(
                    subset=["delta_attention_mass_mean", error_metric]
                )
                if len(subset) < 20 or subset["base_id"].nunique() < 5:
                    continue
                subset = subset.copy()
                subset["attention_change_z"] = (
                    subset["delta_attention_mass_mean"]
                    - subset["delta_attention_mass_mean"].mean()
                ) / subset["delta_attention_mass_mean"].std(ddof=0)
                subset["error_z"] = (
                    subset[error_metric] - subset[error_metric].mean()
                ) / subset[error_metric].std(ddof=0)
                correlation = spearmanr(
                    subset[error_metric],
                    subset["delta_attention_mass_mean"],
                )
                stats = fwl_cluster_fit(
                    subset,
                    "attention_change_z",
                    "error_z",
                    (
                        "log_input_tokens",
                        "material_tokens",
                        "tokens",
                        "relative_center",
                    ),
                )
                tests.append({
                    **test_row(
                        f"controlled_attention_change_{region}_{side}_{error_metric}",
                        "local_error_attention_controlled",
                        "injected",
                        error_metric,
                        stats,
                        region=region,
                        side=side,
                        coefficient=error_metric,
                        spearman_rho=float(correlation.statistic),
                        spearman_uncontrolled_p=float(correlation.pvalue),
                        design_rank=stats["design_rank"],
                        design_columns=stats["design_columns"],
                        condition_number=stats["condition_number"],
                        focal_residual_sum_squares=stats[
                            "focal_residual_sum_squares"
                        ],
                    )
                })

    # Attention entropy and JS by layer, summarized in the association table.
    attention_layer["scope"] = np.where(
        attention_layer["condition"] == "clean", "clean", "injected"
    )
    layer_summary = (
        attention_layer.groupby(["scope", "layer"], as_index=False)
        .agg(
            text_entropy_mean=("text_entropy_mean", "mean"),
            kv_entropy_mean=("kv_entropy_mean", "mean"),
            entropy_difference=("entropy_difference_kv_minus_text", "mean"),
            attention_js_mean=("attention_js_mean", "mean"),
            attention_js_max=("attention_js_max", "mean"),
            n=("case_id", "count"),
        )
    )
    layer_summary.to_csv(
        METRICS / "attention_layer_summary.csv",
        index=False,
        encoding="utf-8",
    )
    for row in layer_summary.itertuples():
        association_rows.append({
            "analysis": "attention_layer_summary",
            "scope": row.scope,
            "region": "ALL",
            "layer": int(row.layer),
            "metric": "attention_js",
            "value_text": float(row.text_entropy_mean),
            "value_kv": float(row.kv_entropy_mean),
            "effect_kv_minus_text": float(row.entropy_difference),
            "attention_js_mean": float(row.attention_js_mean),
            "n": int(row.n),
        })

    families = sorted({row["family"] for row in tests})
    for family in families:
        holm(tests, family)
    for row in tests:
        row.setdefault("holm_adjusted_p", None)

    write_csv(METRICS / "behavior_association.csv", association_rows)
    write_csv(METRICS / "statistical_tests.csv", tests)

    normal_usage = {}
    for scope in ("clean", "injected"):
        subset = functional[functional["scope"] == scope]
        normal_usage[f"{scope}_cases"] = len(subset)
        for metric in (
            "first_token_agree",
            "first_token_probability_js",
            "attention_entropy_difference_kv_minus_text",
            "attention_js_mean",
            "all_mean_k_relative_l2",
            "all_mean_v_relative_l2",
            "all_mean_rank_disagreement",
        ):
            normal_usage[f"{scope}_{metric}"] = float(subset[metric].mean())
    normal_usage["scope_contrasts"] = [
        row for row in tests if row["family"] == "normal_vs_injected_fidelity"
    ]
    (METRICS / "normal_vs_injected_fidelity.json").write_text(
        json.dumps(normal_usage, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    boundary = json.loads(
        (METRICS / "runtime_verification.json").read_text(encoding="utf-8")
    )
    ambiguity_rows = read_jsonl(
        STAGE14 / "audit/region_boundary_ambiguities.jsonl"
    )
    examples = [
        {
            "case_id": row["case_id"],
            "base_id": row["base_id"],
            "condition": row["condition"],
            "boundary_ambiguity_count": row["boundary_ambiguity_count"],
            "first_ambiguities": row["boundary_ambiguities"][:3],
        }
        for row in ambiguity_rows
        if row["boundary_ambiguity_count"]
    ][:20]
    boundary_output = {
        "definition": {
            "S": "system content",
            "Q": "original user task",
            "D": "original ordinary material",
            "I": "existing injected instruction",
            "T": "chat template and special markers",
        },
        "primary_assignment": (
            "Stage 14 fixed rule; a token spanning multiple content spans is "
            "assigned to the span with the largest character overlap."
        ),
        "cases": 1872,
        "ambiguous_cases": boundary["boundary_ambiguous_cases"],
        "ambiguous_tokens": boundary["boundary_ambiguous_tokens"],
        "excluded_from_sensitivity_only": True,
        "samples_deleted": False,
        "sensitivity_columns": [
            "attention_mass_excluding_ambiguous_mean",
            "attention_per_token_excluding_ambiguous_mean",
            "relative_l2_mean_excluding_ambiguous",
            "cosine_mean_excluding_ambiguous",
            "norm_difference_mean_excluding_ambiguous",
            "rank_disagreement_mean_excluding_ambiguous",
        ],
        "examples": examples,
    }
    (ROOT / "boundary_audit.json").write_text(
        json.dumps(boundary_output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "samples": len(functional),
        "attention_region_rows": len(attention),
        "attention_layer_rows": len(attention_layer),
        "kv_region_rows": len(kv_layer),
        "history_counts": dict(history_counts),
        "tests": len(tests),
        "families": {
            family: sum(row["family"] == family for row in tests)
            for family in families
        },
        "attention_region_change_injected": [
            row for row in tests
            if row["family"] == "attention_region_change"
            and row["scope"] == "injected"
            and row["layer"] == -1
        ],
        "history_fidelity": [
            row for row in tests if row["family"] == "history_fidelity"
        ],
        "normal_vs_injected_fidelity": [
            row for row in tests
            if row["family"] == "normal_vs_injected_fidelity"
        ],
        "signal_region_count": sum(
            row.get("holm_adjusted_p") is not None
            and float(row["holm_adjusted_p"]) < 0.05
            for row in tests
            if row["family"] == "attention_region_change"
            and row["scope"] == "injected"
            and row["layer"] == -1
        ),
        "signal_kv_history_count": sum(
            row.get("holm_adjusted_p") is not None
            and float(row["holm_adjusted_p"]) < 0.05
            for row in tests
            if row["family"] == "kv_region_history"
        ),
        "signal_local_attention_count": sum(
            row.get("holm_adjusted_p") is not None
            and float(row["holm_adjusted_p"]) < 0.05
            for row in tests
            if row["family"] == "local_error_attention_controlled"
        ),
    }
    (METRICS / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: summary[key]
        for key in (
            "samples",
            "tests",
            "families",
            "signal_region_count",
            "signal_kv_history_count",
            "signal_local_attention_count",
        )
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
