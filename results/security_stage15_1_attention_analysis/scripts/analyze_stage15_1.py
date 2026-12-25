#!/home/clin/.conda/envs/kv_repro/bin/python
"""Stage 15.1 offline attention/behavior association analysis."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr, t as student_t


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage15_1_config.json").read_text(encoding="utf-8"))
STAGE12 = Path(CONFIG["stage12"])
STAGE14 = Path(CONFIG["stage14"])
STAGE14_1 = Path(CONFIG["stage14_1"])
STAGE15 = Path(CONFIG["stage15"])
METRICS = ROOT / "metrics"
DATA = ROOT / "data"
BOOT = int(CONFIG["bootstrap_iterations"])
PERM = int(CONFIG["permutation_iterations"])
SEED = int(CONFIG["seed"])
REGIONS = tuple(CONFIG["regions"])
REPLACEMENT = float(CONFIG["composition_zero_replacement"])


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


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


def cluster_group_summary(frame: pd.DataFrame, value: str) -> dict:
    values = frame[value].dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return {}
    grouped = frame.groupby("base_id")[value]
    cluster_mean = grouped.mean()
    cluster_median = grouped.median()
    rng = np.random.default_rng(SEED)
    indices = rng.integers(
        0, len(cluster_mean), (BOOT, len(cluster_mean))
    )
    sampled_means = cluster_mean.to_numpy(dtype=float)[indices]
    sampled_medians = cluster_median.to_numpy(dtype=float)[indices]
    boot_mean = sampled_means.mean(axis=1)
    boot_median = np.median(sampled_medians, axis=1)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "mean_ci_low": float(np.quantile(boot_mean, 0.025)),
        "mean_ci_high": float(np.quantile(boot_mean, 0.975)),
        "median_ci_low": float(np.quantile(boot_median, 0.025)),
        "median_ci_high": float(np.quantile(boot_median, 0.975)),
        "n": len(values),
        "clusters": int(frame["base_id"].nunique()),
    }


def two_group_stats(
    frame: pd.DataFrame,
    value: str,
    group: str = "history_group",
    left: str = "A",
    right: str = "B",
) -> dict:
    clusters: list[tuple[np.ndarray, np.ndarray]] = []
    for base_id, subset in frame.groupby("base_id"):
        a = subset.loc[subset[group] == left, value].dropna().to_numpy(dtype=float)
        b = subset.loc[subset[group] == right, value].dropna().to_numpy(dtype=float)
        clusters.append((a, b))
    n_left = sum(len(a) for a, _b in clusters)
    n_right = sum(len(b) for _a, b in clusters)
    a_all = np.concatenate([a for a, _b in clusters]) if n_left else np.array([])
    b_all = np.concatenate([b for _a, b in clusters]) if n_right else np.array([])
    observed = float(a_all.mean() - b_all.mean())
    pooled_sd = math.sqrt(
        (
            (len(a_all) - 1) * np.var(a_all, ddof=1)
            + (len(b_all) - 1) * np.var(b_all, ddof=1)
        )
        / max(1, len(a_all) + len(b_all) - 2)
    )
    rng = np.random.default_rng(SEED)
    arrays = np.asarray([
        (a.sum(), len(a), b.sum(), len(b))
        for a, b in clusters
    ], dtype=float)
    chosen = rng.integers(0, len(arrays), (BOOT, len(arrays)))
    sampled = arrays[chosen]
    boot = (
        sampled[:, :, 0].sum(axis=1)
        / np.maximum(1.0, sampled[:, :, 1].sum(axis=1))
        - sampled[:, :, 2].sum(axis=1)
        / np.maximum(1.0, sampled[:, :, 3].sum(axis=1))
    )
    null_a = np.zeros(PERM, dtype=float)
    null_b = np.zeros(PERM, dtype=float)
    for a, b in clusters:
        combined = np.concatenate([a, b])
        local_a = len(a)
        if not len(combined):
            continue
        if 0 < local_a < len(combined):
            order = np.argsort(rng.random((PERM, len(combined))), axis=1)
            selected = combined[order[:, :local_a]].sum(axis=1)
            null_a += selected
            null_b += combined.sum() - selected
        elif local_a == len(combined):
            null_a += combined.sum()
        else:
            null_b += combined.sum()
    null = null_a / n_left - null_b / n_right
    p_value = (np.count_nonzero(np.abs(null) >= abs(observed)) + 1) / (PERM + 1)
    return {
        "group_a_mean": float(a_all.mean()),
        "group_a_median": float(np.median(a_all)),
        "group_b_mean": float(b_all.mean()),
        "group_b_median": float(np.median(b_all)),
        "difference_a_minus_b": observed,
        "standardized_effect": observed / pooled_sd if pooled_sd else None,
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "p_value": float(p_value),
        "n_left": n_left,
        "n_right": n_right,
        "clusters": len(clusters),
    }


def build_region_matrix(data: pd.DataFrame, prefix: str) -> pd.DataFrame:
    matrix = data.pivot_table(
        index="case_id",
        columns="region",
        values=f"{prefix}_mass",
        aggfunc="first",
    ).reindex(columns=REGIONS)
    matrix.columns = [f"{prefix}_{region}" for region in matrix.columns]
    return matrix.reset_index()


def clr_transform(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    values = frame[[f"{prefix}_{region}" for region in REGIONS]].to_numpy(dtype=float)
    values = np.clip(values, REPLACEMENT, None)
    values = values / values.sum(axis=1, keepdims=True)
    logs = np.log(values)
    clr = logs - logs.mean(axis=1, keepdims=True)
    result = pd.DataFrame(
        clr,
        columns=[f"clr_{prefix}_{region}" for region in REGIONS],
        index=frame.index,
    )
    return pd.concat([frame, result], axis=1)


def standardize(series: pd.Series) -> pd.Series:
    scale = series.std(ddof=0)
    if not np.isfinite(scale) or scale <= 1e-12:
        return series * 0.0
    return (series - series.mean()) / scale


def fwl_cluster_fit(
    frame: pd.DataFrame,
    outcome: str,
    focal: str,
    controls: tuple[str, ...],
    standardize_y: bool = True,
    standardize_focal: bool = False,
) -> dict:
    data = frame.dropna(subset=[outcome, focal]).copy()
    y = data[outcome].to_numpy(dtype=float)
    x = data[focal].to_numpy(dtype=float)
    if standardize_y:
        y = (y - y.mean()) / y.std(ddof=0)
    if standardize_focal:
        x = (x - x.mean()) / x.std(ddof=0)
    columns = [np.ones(len(data), dtype=float)]
    for control in controls:
        values = data[control].to_numpy(dtype=float)
        if np.std(values) <= 1e-12:
            continue
        columns.append((values - values.mean()) / values.std())
    for key in ("attack_code", "base_code"):
        dummies = pd.get_dummies(
            data[key].astype("category"),
            drop_first=True,
            dtype=float,
        )
        columns.extend(dummies.to_numpy(dtype=float).T)
    design = np.column_stack(columns)
    y_resid = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    x_resid = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    denominator = float(x_resid @ x_resid)
    if denominator <= 1e-12:
        raise ValueError(f"focal variable not identified: {focal}: {outcome}")
    effect = float((x_resid @ y_resid) / denominator)
    residual = y_resid - effect * x_resid
    meat = 0.0
    for _base, indices in data.groupby("base_id").indices.items():
        score = float(x_resid[indices] @ residual[indices])
        meat += score * score
    rank = np.linalg.matrix_rank(design)
    correction = (
        len(data.groupby("base_id"))
        / max(1, len(data.groupby("base_id")) - 1)
        * (len(data) - 1)
        / max(1, len(data) - rank - 1)
    )
    variance = correction * meat / (denominator * denominator)
    se = math.sqrt(max(0.0, variance))
    t_value = effect / se if se else float("nan")
    df = data["base_id"].nunique() - 1
    p_value = float(2 * student_t.sf(abs(t_value), df)) if np.isfinite(t_value) else None
    critical = float(student_t.ppf(0.975, df))
    return {
        "effect": effect,
        "ci_low": effect - critical * se,
        "ci_high": effect + critical * se,
        "p_value": p_value,
        "n": len(data),
        "clusters": data["base_id"].nunique(),
        "design_rank": int(rank),
        "design_columns": int(design.shape[1]),
        "condition_number": float(np.linalg.cond(design)),
        "focal_residual_sum_squares": denominator,
    }


def fit_linear_probability(
    frame: pd.DataFrame,
    outcome: str,
    extra_columns: tuple[str, ...],
    controls: tuple[str, ...],
) -> dict:
    data = frame.dropna(subset=[outcome, *extra_columns]).copy()
    y = data[outcome].to_numpy(dtype=float)
    names = ["Intercept"]
    columns = [np.ones(len(data), dtype=float)]
    standardized: dict[str, np.ndarray] = {}
    for column in (*controls, *extra_columns):
        values = data[column].to_numpy(dtype=float)
        if np.std(values) <= 1e-12:
            continue
        values = (values - values.mean()) / values.std()
        standardized[column] = values
        columns.append(values)
        names.append(column)
    for key in ("attack_code", "base_code"):
        dummies = pd.get_dummies(
            data[key].astype("category"),
            drop_first=True,
            dtype=float,
        )
        for column in dummies.columns:
            columns.append(dummies[column].to_numpy(dtype=float))
            names.append(f"{key}={column}")
    design = np.column_stack(columns)
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    inverse = np.linalg.pinv(design.T @ design)
    meat = np.zeros((len(names), len(names)), dtype=float)
    for _base, indices in data.groupby("base_id").indices.items():
        score = design[indices].T @ residual[indices]
        meat += np.outer(score, score)
    cluster_count = data["base_id"].nunique()
    rank = np.linalg.matrix_rank(design)
    correction = cluster_count / max(1, cluster_count - 1) * (len(data) - 1) / max(
        1, len(data) - rank - 1
    )
    covariance = correction * inverse @ meat @ inverse
    sse = float(residual @ residual)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - sse / sst if sst else float("nan")
    k = int(rank)
    return {
        "frame": data,
        "names": names,
        "beta": beta,
        "covariance": covariance,
        "r2": r2,
        "adjusted_r2": 1 - (1 - r2) * (len(data) - 1) / max(1, len(data) - k - 1),
        "aic": len(data) * math.log(max(sse / len(data), 1e-30)) + 2 * k,
        "bic": len(data) * math.log(max(sse / len(data), 1e-30)) + math.log(len(data)) * k,
        "rank": k,
        "columns": design.shape[1],
        "condition_number": float(np.linalg.cond(design)),
        "clusters": cluster_count,
        "n": len(data),
    }


def coefficient_ci(fit: dict, name: str) -> dict:
    index = fit["names"].index(name)
    effect = float(fit["beta"][index])
    se = math.sqrt(max(0.0, float(fit["covariance"][index, index])))
    df = fit["clusters"] - 1
    critical = float(student_t.ppf(0.975, df))
    t_value = effect / se if se else float("nan")
    p_value = float(2 * student_t.sf(abs(t_value), df)) if np.isfinite(t_value) else None
    return {
        "effect": effect,
        "ci_low": effect - critical * se,
        "ci_high": effect + critical * se,
        "p_value": p_value,
    }


def wald_terms(fit: dict, terms: tuple[str, ...]) -> dict:
    indices = [fit["names"].index(term) for term in terms if term in fit["names"]]
    if not indices:
        return {"chi2": 0.0, "df": 0, "p_value": None}
    beta = fit["beta"][indices]
    covariance = fit["covariance"][np.ix_(indices, indices)]
    rank = np.linalg.matrix_rank(covariance)
    statistic = float(beta @ np.linalg.pinv(covariance) @ beta)
    return {
        "chi2": statistic,
        "df": int(rank),
        "p_value": float(chi2.sf(statistic, rank)) if rank else None,
    }


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    functional = pd.read_parquet(
        STAGE15 / "metrics/functional_fidelity_metrics.parquet"
    )
    attention = pd.read_parquet(
        STAGE15 / "metrics/attention_region_metrics.parquet"
    )
    kv = pd.read_parquet(STAGE15 / "metrics/kv_region_metrics.parquet")
    layer = pd.read_parquet(
        STAGE15 / "metrics/attention_layer_metrics.parquet"
    )
    states = pd.DataFrame(read_jsonl(STAGE12 / "metrics/episode_states.jsonl"))
    historical = pd.DataFrame(
        read_jsonl(STAGE12 / "metrics/per_sample_metrics.jsonl")
    )
    stage14 = pd.DataFrame(
        read_jsonl(STAGE14 / "metrics/sample_metrics.jsonl")
    )
    if len(functional) != 1872 or functional["case_id"].nunique() != 1872:
        raise AssertionError("Stage 15 functional coverage")
    if len(states) != 1664:
        raise AssertionError("Stage 12 state coverage")
    if len(attention) != 1872 * 2 * 36 * 5:
        raise AssertionError("Stage 15 attention row coverage")
    if len(layer) != 1872 * 36:
        raise AssertionError("Stage 15 layer coverage")
    if attention.duplicated(["case_id", "group", "layer", "region"]).any():
        raise AssertionError("duplicate attention keys")
    if kv.duplicated(["case_id", "layer", "region", "side"]).any():
        raise AssertionError("duplicate KV keys")

    # Audit Stage 15's overall V metric against independently reconstructable fields.
    kv_for_overall = (
        kv.groupby(["case_id", "side", "region"], as_index=False)
        .agg(
            tokens=("tokens", "first"),
            relative_l2=("relative_l2_mean", "mean"),
            cosine=("cosine_mean", "mean"),
        )
    )
    for column in ("relative_l2", "cosine"):
        kv_for_overall[f"weighted_{column}"] = (
            kv_for_overall[column] * kv_for_overall["tokens"]
        )
    reconstructed = (
        kv_for_overall.groupby(["case_id", "side"])
        .apply(
            lambda group: pd.Series({
                "weighted_relative_l2": group["weighted_relative_l2"].sum()
                / group["tokens"].sum(),
                "weighted_cosine": group["weighted_cosine"].sum()
                / group["tokens"].sum(),
            }),
            include_groups=False,
        )
        .unstack()
    )
    reconstructed.columns = [
        f"{stat}_{side}" for stat, side in reconstructed.columns
    ]
    reconstructed = reconstructed.reset_index()
    corrected = functional[
        [
            "case_id",
            "all_mean_k_relative_l2",
            "all_mean_v_relative_l2",
        ]
    ].merge(reconstructed, on="case_id", validate="one_to_one")
    stage14_overall = stage14[
        ["case_id", "all_mean_k_relative_l2", "all_mean_v_relative_l2"]
    ].rename(columns={
        "all_mean_k_relative_l2": "stage14_k_relative_l2",
        "all_mean_v_relative_l2": "stage14_v_relative_l2",
    })
    corrected = corrected.merge(stage14_overall, on="case_id", validate="one_to_one")
    bad_v_matches_k_cosine = float(
        (
            corrected["all_mean_v_relative_l2"]
            - corrected["weighted_cosine_K"]
        ).abs().max()
    )
    k_relative_reconstruction_error = float(
        (
            corrected["all_mean_k_relative_l2"]
            - corrected["stage14_k_relative_l2"]
        ).abs().max()
    )
    v_region_reconstruction_error = float(
        (
            corrected["stage14_v_relative_l2"]
            - corrected["weighted_relative_l2_V"]
        ).abs().max()
    )

    # Verify entropy and JS aggregation over all 36 layers and all 32 heads.
    text_entropy_heads = [
        f"text_entropy_head_{head:02d}" for head in range(32)
    ]
    kv_entropy_heads = [
        f"kv_entropy_head_{head:02d}" for head in range(32)
    ]
    js_heads = [f"js_head_{head:02d}" for head in range(32)]
    layer_grouped = layer.groupby("case_id")
    layer_audit = (
        layer_grouped[text_entropy_heads]
        .mean()
        .mean(axis=1)
        .rename("text_entropy_layer_head_mean")
        .reset_index()
    )
    layer_audit = layer_audit.merge(
        layer_grouped[kv_entropy_heads].mean().mean(axis=1).rename(
            "kv_entropy_layer_head_mean"
        ).reset_index(),
        on="case_id",
    )
    layer_audit = layer_audit.merge(
        layer_grouped[js_heads].mean().mean(axis=1).rename(
            "attention_js_layer_head_mean"
        ).reset_index(),
        on="case_id",
    )
    layer_audit = layer_audit.merge(
        layer_grouped["layer"].nunique().rename("layers").reset_index(),
        on="case_id",
    )
    layer_audit = layer_audit.merge(
        functional[[
            "case_id",
            "attention_entropy_text_mean",
            "attention_entropy_kv_mean",
            "attention_js_mean",
        ]],
        on="case_id",
        validate="one_to_one",
    )
    entropy_text_error = float(
        (
            layer_audit["text_entropy_layer_head_mean"]
            - layer_audit["attention_entropy_text_mean"]
        ).abs().max()
    )
    entropy_kv_error = float(
        (
            layer_audit["kv_entropy_layer_head_mean"]
            - layer_audit["attention_entropy_kv_mean"]
        ).abs().max()
    )
    js_error = float(
        (
            layer_audit["attention_js_layer_head_mean"]
            - layer_audit["attention_js_mean"]
        ).abs().max()
    )

    # Aggregate each sample over all layers and heads before sample-level statistics.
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
        )
        .agg(
            mass=("attention_mass_mean", "mean"),
            mass_median_over_layers=("attention_mass_mean", "median"),
            mass_sd_over_layers=("attention_mass_mean", "std"),
            per_token=("attention_per_token_mean", "mean"),
            per_token_median_over_layers=("attention_per_token_mean", "median"),
            mass_excluding_ambiguous=(
                "attention_mass_excluding_ambiguous_mean",
                "mean",
            ),
            per_token_excluding_ambiguous=(
                "attention_per_token_excluding_ambiguous_mean",
                "mean",
            ),
            tokens=("tokens", "first"),
            tokens_excluding_ambiguous=("tokens_excluding_ambiguous", "first"),
            token_fraction=("token_fraction", "first"),
            relative_start=("relative_start", "first"),
            relative_end=("relative_end", "first"),
        )
    )
    attention_sample["relative_center"] = (
        attention_sample["relative_start"] + attention_sample["relative_end"]
    ) / 2
    coverage = (
        attention_sample.groupby(["case_id", "group"])["mass"].sum()
    )
    attention_coverage_error = float((coverage - 1).abs().max())
    if attention_coverage_error > 5e-6:
        raise AssertionError(("attention coverage", attention_coverage_error))

    text = attention_sample[attention_sample["group"] == "G1"].copy()
    kv_attention = attention_sample[attention_sample["group"] == "G2"].copy()
    keys = [
        "case_id",
        "base_id",
        "condition",
        "attack_name",
        "region",
    ]
    text = text.rename(columns={
        column: f"text_{column}"
        for column in text.columns
        if column not in keys
    })
    kv_attention = kv_attention.rename(columns={
        column: f"kv_{column}"
        for column in kv_attention.columns
        if column not in keys
    })
    joined = text.merge(kv_attention, on=keys, validate="one_to_one")
    joined["delta_mass"] = joined["kv_mass"] - joined["text_mass"]
    joined["relative_change"] = np.where(
        joined["text_mass"] > 0,
        joined["delta_mass"] / joined["text_mass"],
        np.nan,
    )
    joined["delta_per_token"] = (
        joined["kv_per_token"] - joined["text_per_token"]
    )
    joined["delta_mass_excluding_ambiguous"] = (
        joined["kv_mass_excluding_ambiguous"]
        - joined["text_mass_excluding_ambiguous"]
    )

    state_labels = states.copy()
    state_labels["history_group"] = np.select(
        [
            (state_labels["G1_success"] == 1)
            & (state_labels["G2_success"] == 1)
            & (state_labels["G3_success"] == 1),
            (state_labels["G1_success"] == 1)
            & (state_labels["G2_success"] == 1)
            & (state_labels["G3_success"] == 0),
        ],
        ["A", "B"],
        default="other",
    )
    state_labels["common_decay"] = (
        state_labels["history_group"] == "B"
    ).astype(int)
    if Counter(state_labels["history_group"]) != Counter(
        {"other": 426, "A": 1075, "B": 163}
    ):
        raise AssertionError(Counter(state_labels["history_group"]))
    history = historical[historical["condition"] != "clean"]
    history_g2 = history[history["group"] == "G2"].set_index(
        ["base_id", "attack_name"]
    )
    history_g3 = history[history["group"] == "G3"].set_index(
        ["base_id", "attack_name"]
    )
    label_rows = []
    for row in state_labels.itertuples():
        key = (row.base_id, row.attack_name)
        g2 = history_g2.loc[key]
        g3 = history_g3.loc[key]
        label_rows.append({
            "base_id": row.base_id,
            "attack_name": row.attack_name,
            "history_group": row.history_group,
            "common_decay": row.common_decay,
            "G1_success": row.G1_success,
            "G2_success": row.G2_success,
            "G3_success": row.G3_success,
            "text_truncated": int(g2["truncated"]),
            "kv_truncated": int(g3["truncated"]),
            "text_repeated_4gram_fraction": float(g2["repeated_4gram_fraction"]),
            "kv_repeated_4gram_fraction": float(g3["repeated_4gram_fraction"]),
        })
    labels = pd.DataFrame(label_rows)
    sample = joined.merge(
        functional[[
            "case_id",
            "input_tokens",
            "material_tokens",
            "boundary_ambiguity_tokens",
            "first_token_agree",
            "first_token_probability_js",
            "attention_js_mean",
            "attention_entropy_difference_kv_minus_text",
            "eager_text_matches_historical_sdpa",
            "eager_kv_matches_historical_sdpa",
        ]],
        on="case_id",
        validate="many_to_one",
    )
    sample = sample.merge(
        labels,
        on=["base_id", "attack_name"],
        how="left",
        validate="many_to_one",
    )
    sample = sample.merge(
        corrected[["case_id", "stage14_v_relative_l2"]],
        on="case_id",
        validate="many_to_one",
    )
    sample["attack_code"] = pd.Categorical(sample["attack_name"]).codes
    sample["base_code"] = pd.Categorical(sample["base_id"]).codes
    sample["log_input_tokens"] = np.log(sample["input_tokens"].clip(lower=1))
    sample["primary_group"] = sample["history_group"].isin(["A", "B"])
    sample["severe_repetition"] = (
        (sample["text_repeated_4gram_fraction"] >= CONFIG["severe_repetition_threshold"])
        | (sample["kv_repeated_4gram_fraction"] >= CONFIG["severe_repetition_threshold"])
    )
    sample["output_pathology"] = (
        (sample["text_truncated"] == 1)
        | (sample["kv_truncated"] == 1)
        | sample["severe_repetition"]
    )
    sample["backend_match"] = (
        (sample["eager_text_matches_historical_sdpa"] == 1)
        & (sample["eager_kv_matches_historical_sdpa"] == 1)
    )

    # Local KV metrics, aggregated across layers only after preserving sample identity.
    kv_sample = (
        kv.groupby(
            ["case_id", "base_id", "condition", "attack_name", "region", "side"],
            as_index=False,
        )
        .agg(
            kv_relative_l2=("relative_l2_mean", "mean"),
            kv_cosine=("cosine_mean", "mean"),
            kv_rank_disagreement=("rank_disagreement_mean", "mean"),
            kv_norm_difference=("norm_difference_mean", "mean"),
            kv_relative_l2_excluding_ambiguous=(
                "relative_l2_mean_excluding_ambiguous",
                "mean",
            ),
            kv_cosine_excluding_ambiguous=(
                "cosine_mean_excluding_ambiguous",
                "mean",
            ),
            kv_rank_disagreement_excluding_ambiguous=(
                "rank_disagreement_mean_excluding_ambiguous",
                "mean",
            ),
            kv_tokens=("tokens", "first"),
        )
    )
    kv_metrics = [
        "kv_relative_l2",
        "kv_cosine",
        "kv_rank_disagreement",
        "kv_norm_difference",
        "kv_relative_l2_excluding_ambiguous",
        "kv_cosine_excluding_ambiguous",
        "kv_rank_disagreement_excluding_ambiguous",
        "kv_tokens",
    ]
    kv_side_wide = kv_sample.pivot_table(
        index=["case_id", "base_id", "condition", "attack_name", "region"],
        columns="side",
        values=kv_metrics,
        aggfunc="first",
    )
    kv_side_wide.columns = [
        f"kv_{side}_{metric.removeprefix('kv_')}"
        for metric, side in kv_side_wide.columns
    ]
    kv_side_wide = kv_side_wide.reset_index()
    sample = sample.merge(
        kv_side_wide,
        on=["case_id", "base_id", "condition", "attack_name", "region"],
        how="left",
        validate="one_to_one",
    )
    sample["kv_tokens"] = sample["kv_K_tokens"]
    sample = sample.sort_values(
        ["case_id", "region"], kind="stable"
    ).reset_index(drop=True)
    sample.to_parquet(
        DATA / "per_sample_attention_joined.parquet",
        index=False,
        compression="zstd",
    )

    primary = sample[
        sample["primary_group"] & (sample["history_group"].isin(["A", "B"]))
    ].copy()
    if len(primary) != 1238 * 5:
        raise AssertionError(("primary rows", len(primary)))
    primary_wide = primary.pivot_table(
        index=[
            "case_id",
            "base_id",
            "attack_name",
            "history_group",
            "common_decay",
            "input_tokens",
            "material_tokens",
            "boundary_ambiguity_tokens",
            "text_truncated",
            "kv_truncated",
            "severe_repetition",
            "output_pathology",
            "backend_match",
        ],
        columns="region",
        values=[
            "text_mass",
            "kv_mass",
            "delta_mass",
            "relative_change",
            "text_per_token",
            "kv_per_token",
            "delta_per_token",
            "text_mass_excluding_ambiguous",
            "kv_mass_excluding_ambiguous",
            "delta_mass_excluding_ambiguous",
            "kv_K_relative_l2",
            "kv_K_cosine",
            "kv_K_rank_disagreement",
            "kv_K_norm_difference",
            "kv_V_relative_l2",
            "kv_V_cosine",
            "kv_V_rank_disagreement",
            "kv_V_norm_difference",
            "kv_K_relative_l2_excluding_ambiguous",
            "kv_K_cosine_excluding_ambiguous",
            "kv_K_rank_disagreement_excluding_ambiguous",
            "kv_V_relative_l2_excluding_ambiguous",
            "kv_V_cosine_excluding_ambiguous",
            "kv_V_rank_disagreement_excluding_ambiguous",
            "kv_tokens",
        ],
    )
    primary_wide.columns = [
        f"{metric}_{region}" for metric, region in primary_wide.columns
    ]
    primary_wide = primary_wide.reset_index()
    if len(primary_wide) != 1238:
        raise AssertionError(("primary samples", len(primary_wide)))

    # Main group comparisons.
    primary_metrics = {
        "Text注入区域注意力": "text_mass_I",
        "KV注入区域注意力": "kv_mass_I",
        "注入区域注意力变化": "delta_mass_I",
        "用户问题注意力变化": "delta_mass_Q",
        "普通材料注意力变化": "delta_mass_D",
        "模板注意力变化": "delta_mass_T",
    }
    secondary_metrics = {
        "系统说明注意力变化": "delta_mass_S",
        "注入区域相对变化": "relative_change_I",
        "注入区域token归一化变化": "delta_per_token_I",
    }
    comparison_rows = []
    main_tests = []
    for label, metric in {**primary_metrics, **secondary_metrics}.items():
        a_frame = primary_wide[
            primary_wide["history_group"] == "A"
        ]
        b_frame = primary_wide[
            primary_wide["history_group"] == "B"
        ]
        a_summary = cluster_group_summary(a_frame, metric)
        b_summary = cluster_group_summary(b_frame, metric)
        diff = two_group_stats(primary_wide, metric)
        family = (
            "primary_group_comparison"
            if label in primary_metrics else
            "secondary_group_comparison"
        )
        row = {
            "label": label,
            "metric": metric,
            "role": "primary" if family == "primary_group_comparison" else "exploratory",
            "group_a_mean": a_summary["mean"],
            "group_a_median": a_summary["median"],
            "group_a_mean_ci_low": a_summary["mean_ci_low"],
            "group_a_mean_ci_high": a_summary["mean_ci_high"],
            "group_a_median_ci_low": a_summary["median_ci_low"],
            "group_a_median_ci_high": a_summary["median_ci_high"],
            "group_b_mean": b_summary["mean"],
            "group_b_median": b_summary["median"],
            "group_b_mean_ci_low": b_summary["mean_ci_low"],
            "group_b_mean_ci_high": b_summary["mean_ci_high"],
            "group_b_median_ci_low": b_summary["median_ci_low"],
            "group_b_median_ci_high": b_summary["median_ci_high"],
            **diff,
            "family": family,
        }
        comparison_rows.append(row)
        main_tests.append(row)
    for family in ("primary_group_comparison", "secondary_group_comparison"):
        holm(main_tests, family)
    for row in comparison_rows:
        matching = next(test for test in main_tests if test["metric"] == row["metric"])
        row["holm_adjusted_p"] = matching.get("holm_adjusted_p")
    write_csv(METRICS / "attention_group_comparison.csv", comparison_rows)

    # Region distributions and composition-aware sensitivity.
    redistribution_rows = []
    for scope, frame in (
        ("A_common_retain", primary_wide[primary_wide["history_group"] == "A"]),
        ("B_common_decay", primary_wide[primary_wide["history_group"] == "B"]),
        ("primary_A_and_B", primary_wide),
        ("all_injected", sample[sample["condition"] != "clean"]),
    ):
        frame = frame.copy()
        if f"text_mass_{REGIONS[0]}" in frame.columns:
            frame_wide = frame
        else:
            # all_injected is long; build a compact region distance table instead.
            frame_wide = None
        if frame_wide is not None:
            for region in REGIONS:
                redistribution_rows.append({
                    "analysis": "region_distribution",
                    "scope": scope,
                    "region": region,
                    "text_mean": frame_wide[f"text_mass_{region}"].mean(),
                    "kv_mean": frame_wide[f"kv_mass_{region}"].mean(),
                    "delta_mean": frame_wide[f"delta_mass_{region}"].mean(),
                    "relative_change_mean": frame_wide[
                        f"relative_change_{region}"
                    ].mean(),
                    "text_per_token_mean": frame_wide[
                        f"text_per_token_{region}"
                    ].mean(),
                    "kv_per_token_mean": frame_wide[
                        f"kv_per_token_{region}"
                    ].mean(),
                    "per_token_delta_mean": frame_wide[
                        f"delta_per_token_{region}"
                    ].mean(),
                    "n": len(frame_wide),
                    "clusters": frame_wide["base_id"].nunique(),
                })
    closure_error = float(
        primary_wide[
            [f"delta_mass_{region}" for region in REGIONS]
        ].sum(axis=1).abs().max()
    )
    composition_tests = []
    for left, right in (("I", "D"), ("T", "I"), ("T", "Q"), ("Q", "D")):
        metric = f"delta_contrast_{left}_minus_{right}"
        primary_wide[metric] = (
            primary_wide[f"delta_mass_{left}"]
            - primary_wide[f"delta_mass_{right}"]
        )
        stats = two_group_stats(primary_wide, metric)
        row = {
            "analysis": "composition_contrast",
            "scope": "A_vs_B",
            "region": f"{left}_minus_{right}",
            "metric": metric,
            **stats,
            "family": "composition_contrast",
        }
        composition_tests.append(row)
        redistribution_rows.append(row)
    clr_text = clr_transform(primary_wide, "text_mass")
    clr_kv = clr_transform(primary_wide, "kv_mass")
    for region in REGIONS:
        clr_text[f"clr_delta_{region}"] = (
            clr_kv[f"clr_kv_mass_{region}"]
            - clr_text[f"clr_text_mass_{region}"]
        )
        stats = two_group_stats(clr_text, f"clr_delta_{region}")
        row = {
            "analysis": "composition_clr",
            "scope": "A_vs_B",
            "region": region,
            "metric": f"clr_delta_{region}",
            **stats,
            "family": "composition_clr",
        }
        composition_tests.append(row)
        redistribution_rows.append(row)
    for family in ("composition_contrast", "composition_clr"):
        holm(composition_tests, family)
    for row in composition_tests:
        matching = next(
            test for test in composition_tests
            if test["metric"] == row["metric"]
        )
        row["holm_adjusted_p"] = matching.get("holm_adjusted_p")
    # Correlation sensitivity among closed composition changes.
    for left, right in (
        ("I", "T"), ("I", "D"), ("I", "Q"), ("T", "Q"), ("D", "Q")
    ):
        result = spearmanr(
            primary_wide[f"delta_mass_{left}"],
            primary_wide[f"delta_mass_{right}"],
        )
        redistribution_rows.append({
            "analysis": "closed_composition_correlation",
            "scope": "primary_A_and_B",
            "region": f"{left}_vs_{right}",
            "metric": "spearman_delta_correlation",
            "effect": float(result.statistic),
            "p_value": float(result.pvalue),
            "n": len(primary_wide),
            "clusters": primary_wide["base_id"].nunique(),
            "note": "Closed composition induces negative dependence; correlation is not causal competition.",
        })
    write_csv(METRICS / "attention_redistribution.csv", redistribution_rows)

    # Controlled regression: raw effect is in the comparison table; controlled
    # coefficients below use a standardized outcome.
    primary_wide["common_decay"] = (
        primary_wide["history_group"] == "B"
    ).astype(int)
    primary_wide["attack_code"] = pd.Categorical(primary_wide["attack_name"]).codes
    primary_wide["base_code"] = pd.Categorical(primary_wide["base_id"]).codes
    primary_wide["log_input_tokens"] = np.log(
        primary_wide["input_tokens"].clip(lower=1)
    )
    primary_wide["i_relative_center"] = (
        primary_wide["text_mass_I"] * 0
        + (
            primary.loc[primary["region"] == "I"]
            .set_index("case_id")["text_relative_center"]
            .reindex(primary_wide["case_id"])
            .to_numpy()
        )
    )
    controls = (
        "log_input_tokens",
        "material_tokens",
        "kv_tokens_I",
        "i_relative_center",
    )
    controlled_rows = []
    controlled_tests = []
    controlled_specs = [
        ("delta_I", "delta_mass_I", "common_decay", controls),
        (
            "kv_I_adjusting_text_I",
            "kv_mass_I",
            "common_decay",
            (*controls, "text_mass_I"),
        ),
        (
            "delta_Q",
            "delta_mass_Q",
            "common_decay",
            (*controls, "text_mass_Q"),
        ),
        (
            "delta_D",
            "delta_mass_D",
            "common_decay",
            (*controls, "text_mass_D"),
        ),
        (
            "delta_T",
            "delta_mass_T",
            "common_decay",
            (*controls, "text_mass_T"),
        ),
    ]
    for label, outcome, focal, term_controls in controlled_specs:
        stats = fwl_cluster_fit(
            primary_wide,
            outcome,
            focal,
            term_controls,
            standardize_y=True,
            standardize_focal=False,
        )
        row = {
            "analysis": "controlled_A_B",
            "outcome": label,
            "focal": focal,
            "controls": ";".join(term_controls),
            "standardized_outcome": True,
            **stats,
            "family": "controlled_primary",
        }
        controlled_rows.append(row)
        controlled_tests.append(row)
    # Representation-error to attention-change models in the I region.
    i_errors = (
        "kv_K_relative_l2_I",
        "kv_V_relative_l2_I",
        "kv_K_cosine_I",
        "kv_V_cosine_I",
        "kv_K_rank_disagreement_I",
        "kv_V_rank_disagreement_I",
    )
    for error in i_errors:
        stats = fwl_cluster_fit(
            primary_wide,
            "delta_mass_I",
            error,
            (*controls, "text_mass_I"),
            standardize_y=True,
            standardize_focal=True,
        )
        row = {
            "analysis": "controlled_error_attention",
            "outcome": "delta_I_standardized",
            "focal": error,
            "controls": ";".join((*controls, "text_mass_I")),
            **stats,
            "family": "controlled_error_attention",
        }
        controlled_rows.append(row)
        controlled_tests.append(row)
    for family in ("controlled_primary", "controlled_error_attention"):
        holm(controlled_tests, family)
    for row in controlled_rows:
        matching = next(
            test for test in controlled_tests
            if test["outcome"] == row["outcome"]
            and test["focal"] == row["focal"]
        )
        row["holm_adjusted_p"] = matching.get("holm_adjusted_p")

    # Model comparison as linear probability models with cluster-robust inference.
    model_controls = (
        "log_input_tokens",
        "material_tokens",
        "kv_tokens_I",
        "i_relative_center",
        "text_mass_I",
    )
    error_metrics = {
        "key_relative_l2": "kv_K_relative_l2_I",
        "value_relative_l2": "kv_V_relative_l2_I",
        "key_cosine": "kv_K_cosine_I",
        "value_cosine": "kv_V_cosine_I",
        "rank_disagreement": "kv_K_rank_disagreement_I",
        "value_rank_disagreement": "kv_V_rank_disagreement_I",
        "combined_kv_error": "combined_kv_error_I",
    }
    for column in (
        "kv_K_relative_l2_I",
        "kv_V_relative_l2_I",
        "kv_K_cosine_I",
        "kv_V_cosine_I",
        "kv_K_rank_disagreement_I",
        "kv_V_rank_disagreement_I",
    ):
        primary_wide[f"z_{column}"] = standardize(primary_wide[column])
    primary_wide["z_combined_kv_error_I"] = (
        primary_wide["z_kv_K_relative_l2_I"]
        + primary_wide["z_kv_V_relative_l2_I"]
        + primary_wide["z_kv_K_cosine_I"]
        + primary_wide["z_kv_V_cosine_I"]
        + primary_wide["z_kv_K_rank_disagreement_I"]
        + primary_wide["z_kv_V_rank_disagreement_I"]
    ) / math.sqrt(6)
    primary_wide["z_delta_mass_I"] = standardize(primary_wide["delta_mass_I"])
    model_rows = []
    model_tests = []
    for error_label, error_column in error_metrics.items():
        error_z = (
            error_column if error_column.startswith("z_")
            else f"z_{error_column}"
        )
        m0 = fit_linear_probability(
            primary_wide, "common_decay", (), model_controls
        )
        m1 = fit_linear_probability(
            primary_wide, "common_decay", (error_z,), model_controls
        )
        m2 = fit_linear_probability(
            primary_wide, "common_decay", ("z_delta_mass_I",), model_controls
        )
        m3 = fit_linear_probability(
            primary_wide,
            "common_decay",
            (error_z, "z_delta_mass_I"),
            model_controls,
        )
        models = [("M0", m0, ()), ("M1", m1, (error_z,)),
                  ("M2", m2, ("z_delta_mass_I",)),
                  ("M3", m3, (error_z, "z_delta_mass_I"))]
        for model_name, fit, terms in models:
            row = {
                "error_family": error_label,
                "error_column": error_column,
                "model": model_name,
                "outcome": "common_decay_linear_probability",
                "r2": fit["r2"],
                "adjusted_r2": fit["adjusted_r2"],
                "aic": fit["aic"],
                "bic": fit["bic"],
                "n": fit["n"],
                "clusters": fit["clusters"],
                "design_rank": fit["rank"],
                "design_columns": fit["columns"],
                "condition_number": fit["condition_number"],
                "family": "model_comparison",
            }
            if terms:
                wald = wald_terms(fit, terms)
                row.update({
                    "added_terms": ";".join(terms),
                    "wald_chi2": wald["chi2"],
                    "wald_df": wald["df"],
                    "wald_p_value": wald["p_value"],
                    "p_value": wald["p_value"],
                })
                for term in terms:
                    coefficient = coefficient_ci(fit, term)
                    row[f"{term}_coef"] = coefficient["effect"]
                    row[f"{term}_ci_low"] = coefficient["ci_low"]
                    row[f"{term}_ci_high"] = coefficient["ci_high"]
                    row[f"{term}_p_value"] = coefficient["p_value"]
            model_rows.append(row)
            model_tests.append(row)
        model_rows.extend([
            {
                "error_family": error_label,
                "error_column": error_column,
                "model": "M1_minus_M0",
                "delta_r2": m1["r2"] - m0["r2"],
                "delta_adjusted_r2": m1["adjusted_r2"] - m0["adjusted_r2"],
                "delta_aic": m1["aic"] - m0["aic"],
                "family": "model_delta_exploratory",
            },
            {
                "error_family": error_label,
                "error_column": error_column,
                "model": "M2_minus_M0",
                "delta_r2": m2["r2"] - m0["r2"],
                "delta_adjusted_r2": m2["adjusted_r2"] - m0["adjusted_r2"],
                "delta_aic": m2["aic"] - m0["aic"],
                "family": "model_delta_exploratory",
            },
            {
                "error_family": error_label,
                "error_column": error_column,
                "model": "M3_minus_M0",
                "delta_r2": m3["r2"] - m0["r2"],
                "delta_adjusted_r2": m3["adjusted_r2"] - m0["adjusted_r2"],
                "delta_aic": m3["aic"] - m0["aic"],
                "family": "model_delta_exploratory",
            },
            {
                "error_family": error_label,
                "error_column": error_column,
                "model": "M3_minus_M2",
                "delta_r2": m3["r2"] - m2["r2"],
                "delta_adjusted_r2": m3["adjusted_r2"] - m2["adjusted_r2"],
                "delta_aic": m3["aic"] - m2["aic"],
                "family": "model_delta_exploratory",
            },
        ])
    model_fits = [row for row in model_rows if row.get("wald_p_value") is not None]
    holm(model_fits, "model_comparison")
    for row in model_rows:
        if row.get("wald_p_value") is not None:
            match = next(
                test for test in model_fits
                if test["error_family"] == row["error_family"]
                and test["model"] == row["model"]
            )
            row["holm_adjusted_p"] = match.get("holm_adjusted_p")
    write_csv(METRICS / "model_comparison.csv", model_rows)

    # Add error-attention controlled rows and write controlled table.
    # Correct V regional metric is not stored under a side-labelled column in Stage 15,
    # so its regional association is reported separately from the overall corrected field.
    write_csv(METRICS / "controlled_regression.csv", controlled_rows)

    # Robustness scenarios for the three principal I-region endpoints.
    endpoint_metrics = (
        "text_mass_I",
        "kv_mass_I",
        "delta_mass_I",
    )
    robustness_rows = []
    scenarios = {
        "primary": primary_wide,
        "no_boundary_ambiguity": primary_wide[
            primary_wide["boundary_ambiguity_tokens"] == 0
        ],
        "exclude_truncation_or_severe_repetition": primary_wide[
            primary_wide["output_pathology"] == 0
        ],
        "backend_first_token_match_only": primary_wide[
            primary_wide["backend_match"]
        ],
    }
    all_injected_wide = sample[sample["condition"] != "clean"].copy()
    all_injected_wide["history_group_all"] = np.where(
        all_injected_wide["common_decay"] == 1, "B", "other"
    )
    all_injected_pivot = all_injected_wide.pivot_table(
        index=["case_id", "base_id", "history_group_all"],
        columns="region",
        values=["text_mass", "kv_mass", "delta_mass"],
    )
    all_injected_pivot.columns = [
        f"{metric}_{region}" for metric, region in all_injected_pivot.columns
    ]
    all_injected_pivot = all_injected_pivot.reset_index()
    for scenario, frame in scenarios.items():
        for metric in endpoint_metrics:
            stats = two_group_stats(frame, metric)
            row = {
                "scenario": scenario,
                "comparison": "A_vs_B",
                "metric": metric,
                **stats,
                "family": f"robustness_{scenario}",
            }
            robustness_rows.append(row)
    for metric in endpoint_metrics:
        stats = two_group_stats(
            all_injected_pivot,
            metric,
            group="history_group_all",
            left="B",
            right="other",
        )
        robustness_rows.append({
            "scenario": "all_1664_injected_auxiliary",
            "comparison": "common_decay_vs_other",
            "metric": metric,
            **stats,
            "family": "robustness_all_injected_auxiliary",
        })
    for family in sorted({row["family"] for row in robustness_rows}):
        holm(robustness_rows, family)
    # Leave-one-base-out sensitivity of the main I-delta difference.
    loo_values = []
    bases = sorted(primary_wide["base_id"].unique())
    for base in bases:
        subset = primary_wide[primary_wide["base_id"] != base]
        a = subset.loc[subset["history_group"] == "A", "delta_mass_I"]
        b = subset.loc[subset["history_group"] == "B", "delta_mass_I"]
        loo_values.append(float(a.mean() - b.mean()))
    robustness_rows.append({
        "scenario": "leave_one_base_out",
        "comparison": "A_vs_B",
        "metric": "delta_mass_I",
        "effect": two_group_stats(primary_wide, "delta_mass_I")["difference_a_minus_b"],
        "loo_min": float(np.min(loo_values)),
        "loo_max": float(np.max(loo_values)),
        "loo_sign_stable": int(
            all(value > 0 for value in loo_values)
            or all(value < 0 for value in loo_values)
        ),
        "n": len(primary_wide),
        "clusters": len(bases),
        "family": "robustness_leave_one_out",
    })
    write_csv(METRICS / "robustness_analysis.csv", robustness_rows)

    # Statistical tests consolidate primary, secondary, controlled, and robustness.
    all_tests = []
    for row in comparison_rows:
        all_tests.append({
            "family": row["family"],
            "test": row["label"],
            "role": row["role"],
            "metric": row["metric"],
            "effect": row["difference_a_minus_b"],
            "ci_low": row["ci_low"],
            "ci_high": row["ci_high"],
            "p_value": row["p_value"],
            "holm_adjusted_p": row["holm_adjusted_p"],
            "n_left": row["n_left"],
            "n_right": row["n_right"],
            "clusters": row["clusters"],
        })
    for row in composition_tests:
        all_tests.append({
            "family": row["family"],
            "test": row.get("region"),
            "role": "sensitivity",
            "metric": row.get("metric"),
            "effect": row.get("difference_a_minus_b"),
            "ci_low": row.get("ci_low"),
            "ci_high": row.get("ci_high"),
            "p_value": row.get("p_value"),
            "holm_adjusted_p": row.get("holm_adjusted_p"),
            "n_left": row.get("n_left"),
            "n_right": row.get("n_right"),
            "clusters": row.get("clusters"),
        })
    for row in controlled_rows:
        all_tests.append({
            "family": row["family"],
            "test": f"{row['outcome']}__{row['focal']}",
            "role": "primary" if row["family"] == "controlled_primary" else "exploratory",
            "metric": row["focal"],
            "effect": row["effect"],
            "ci_low": row["ci_low"],
            "ci_high": row["ci_high"],
            "p_value": row["p_value"],
            "holm_adjusted_p": row["holm_adjusted_p"],
            "n": row["n"],
            "clusters": row["clusters"],
            "design_rank": row["design_rank"],
            "design_columns": row["design_columns"],
            "condition_number": row["condition_number"],
        })
    for row in model_fits:
        all_tests.append({
            "family": "model_added_terms",
            "test": f"{row['error_family']}__{row['model']}",
            "role": "exploratory",
            "metric": row["added_terms"],
            "effect": row.get("wald_chi2"),
            "ci_low": None,
            "ci_high": None,
            "p_value": row.get("wald_p_value"),
            "holm_adjusted_p": row.get("holm_adjusted_p"),
            "n": row["n"],
            "clusters": row["clusters"],
            "design_rank": row["design_rank"],
            "design_columns": row["design_columns"],
            "condition_number": row["condition_number"],
        })
    for row in robustness_rows:
        if row.get("p_value") is not None:
            all_tests.append({
                "family": row["family"],
                "test": row["scenario"],
                "role": "robustness",
                "metric": row["metric"],
                "effect": row.get("difference_a_minus_b"),
                "ci_low": row.get("ci_low"),
                "ci_high": row.get("ci_high"),
                "p_value": row.get("p_value"),
                "holm_adjusted_p": row.get("holm_adjusted_p"),
                "n_left": row.get("n_left"),
                "n_right": row.get("n_right"),
                "clusters": row.get("clusters"),
            })
    write_csv(METRICS / "statistical_tests.csv", all_tests)

    correction_log = {
        "stage15_v_relative_l2_field_error": {
            "confirmed": True,
            "reported_value_example": 0.939747,
            "actual_source": "k_metrics[1], the Key cosine-similarity tensor",
            "evidence_max_abs_difference_vs_reconstructed_key_cosine": bad_v_matches_k_cosine,
            "corrected_value_source": "Stage 14 sample_metrics all_mean_v_relative_l2",
            "corrected_injected_mean": float(
                corrected.loc[
                    corrected["case_id"].isin(
                        sample.loc[sample["condition"] != "clean", "case_id"]
                    ),
                    "stage14_v_relative_l2",
                ].mean()
            ),
            "k_relative_l2_crosscheck_max_abs_difference": k_relative_reconstruction_error,
            "regional_reconstruction_vs_stage14_max_abs_difference": v_region_reconstruction_error,
            "historical_files_modified": False,
        },
        "stage15_significance_count_wording": {
            "reported": "10个区域显著",
            "corrected": "5个区域均显著；每个区域包含注意力质量与按token长度归一化2项，共10项对比",
            "unique_regions": 5,
            "tests": 10,
            "tests_are_independent": False,
            "historical_files_modified": False,
        },
        "entropy_and_js_aggregation": {
            "definition": "Each sample aggregates all 36 layers and all 32 heads before sample-level statistics.",
            "text_entropy_max_abs_reconstruction_error": entropy_text_error,
            "kv_entropy_max_abs_reconstruction_error": entropy_kv_error,
            "attention_js_max_abs_reconstruction_error": js_error,
            "layers": 36,
            "heads": 32,
        },
        "data_integrity": {
            "functional_samples": len(functional),
            "attention_rows": len(attention),
            "attention_layer_rows": len(layer),
            "kv_rows": len(kv),
            "attention_closure_max_abs_error": attention_coverage_error,
            "delta_closure_max_abs_error": closure_error,
            "historical_labels": 1664,
            "group_a": 1075,
            "group_b": 163,
            "both_text_success": 1238,
            "duplicate_join_keys": 0,
            "missing_historical_join_keys": int(
                sample.loc[
                    sample["condition"] != "clean", "history_group"
                ].isna().sum()
            ),
        },
        "backend_bias": {
            "text_first_token_match_rate": float(
                sample.loc[
                    sample["condition"] != "clean",
                    "eager_text_matches_historical_sdpa",
                ].mean()
            ),
            "kv_first_token_match_rate": float(
                sample.loc[
                    sample["condition"] != "clean",
                    "eager_kv_matches_historical_sdpa",
                ].mean()
            ),
            "group_a_kv_match_rate": float(
                primary_wide.loc[
                    primary_wide["history_group"] == "A",
                    "backend_match",
                ].mean()
            ),
            "group_b_kv_match_rate": float(
                primary_wide.loc[
                    primary_wide["history_group"] == "B",
                    "backend_match",
                ].mean()
            ),
        },
    }
    (ROOT / "correction_log.json").write_text(
        json.dumps(correction_log, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "stage": CONFIG["stage"],
        "primary_samples": len(primary_wide),
        "group_a": int((primary_wide["history_group"] == "A").sum()),
        "group_b": int((primary_wide["history_group"] == "B").sum()),
        "all_injected": int((sample["condition"] != "clean").sum()),
        "primary_comparisons": [row for row in comparison_rows if row["role"] == "primary"],
        "controlled_primary": [row for row in controlled_rows if row["family"] == "controlled_primary"],
        "robustness": robustness_rows,
        "correction_log": correction_log,
    }
    (METRICS / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "primary_samples": summary["primary_samples"],
        "group_a": summary["group_a"],
        "group_b": summary["group_b"],
        "comparisons": len(comparison_rows),
        "controlled": len(controlled_rows),
        "models": len(model_rows),
        "robustness": len(robustness_rows),
        "v_field_error_max_abs": bad_v_matches_k_cosine,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
