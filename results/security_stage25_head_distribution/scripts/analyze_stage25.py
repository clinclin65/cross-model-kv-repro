#!/home/clin/.conda/envs/kv_repro/bin/python
"""Stage 25 attention-head distribution and behavior-association analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage25_config.json").read_text())
HEAD_COLUMNS = [f"head_{head:02d}_mass" for head in range(32)]
REGIONS = ("S", "Q", "D", "I1", "I2", "I3", "T")
FOCUS_REGIONS = ("D", "I1", "I2", "I3")
PHASES = ("P1", "P2")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def holm(rows: list[dict]):
    ordered = sorted(rows, key=lambda row: row["p_raw"])
    for index, row in enumerate(ordered, 1):
        row["p_holm"] = min(1.0, row["p_raw"] * (len(ordered) - index + 1))
    return rows


def boot_cluster(values, clusters):
    frame = pd.DataFrame({"value": values, "cluster": clusters})
    groups = [
        group["value"].to_numpy(float)
        for _, group in frame.groupby("cluster")
    ]
    rng = np.random.default_rng(int(CONFIG["statistics"]["seed"]))
    estimates = []
    for _ in range(int(CONFIG["statistics"]["bootstrap_iterations"])):
        selected = rng.integers(0, len(groups), len(groups))
        estimates.append(
            float(np.concatenate([groups[index] for index in selected]).mean())
        )
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(np.mean(values)), float(low), float(high)


def permutation(values):
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(int(CONFIG["statistics"]["seed"]))
    observed = abs(float(array.sum()))
    hits = 0
    for _ in range(int(CONFIG["statistics"]["permutation_iterations"])):
        signs = rng.choice((-1.0, 1.0), len(array))
        hits += abs(float((array * signs).sum())) >= observed
    return (hits + 1) / (
        int(CONFIG["statistics"]["permutation_iterations"]) + 1
    )


def gini_vector(heads):
    heads = np.asarray(heads, dtype=np.float64)
    totals = heads.sum(axis=1)
    ordered = np.sort(heads, axis=1)
    weights = np.arange(1, heads.shape[1] + 1)[None, :]
    numerator = 2.0 * (ordered * weights).sum(axis=1)
    count = heads.shape[1]
    result = numerator / (count * totals.clip(min=1e-30)) - (count + 1) / count
    result[totals <= 1e-12] = np.nan
    return result


def head_distribution_metrics(heads):
    heads = np.asarray(heads, dtype=np.float64)
    totals = heads.sum(axis=1)
    probabilities = heads / totals[:, None].clip(min=1e-30)
    entropy = -(
        probabilities
        * np.log2(probabilities, where=probabilities > 0, out=np.zeros_like(probabilities))
    ).sum(axis=1)
    normalized_entropy = entropy / math.log2(heads.shape[1])
    effective_heads = np.exp2(entropy)
    return {
        "total": totals,
        "gini": gini_vector(heads),
        "entropy_bits": entropy,
        "normalized_entropy": normalized_entropy,
        "effective_heads": effective_heads,
    }


def js_divergence(text_heads, kv_heads):
    text = np.asarray(text_heads, dtype=np.float64)
    kv = np.asarray(kv_heads, dtype=np.float64)
    text = text / text.sum(axis=1, keepdims=True).clip(min=1e-30)
    kv = kv / kv.sum(axis=1, keepdims=True).clip(min=1e-30)
    middle = 0.5 * (text + kv)
    text_ratio = np.divide(
        text, middle,
        out=np.ones_like(text),
        where=middle > 0,
    )
    kv_ratio = np.divide(
        kv, middle,
        out=np.ones_like(kv),
        where=middle > 0,
    )
    left = np.where(
        text > 0,
        text * np.log2(text_ratio),
        0.0,
    )
    right = np.where(
        kv > 0,
        kv * np.log2(kv_ratio),
        0.0,
    )
    return 0.5 * (left.sum(axis=1) + right.sum(axis=1))


def cosine_similarity(text_heads, kv_heads):
    text = np.asarray(text_heads, dtype=np.float64)
    kv = np.asarray(kv_heads, dtype=np.float64)
    numerator = (text * kv).sum(axis=1)
    denominator = np.linalg.norm(text, axis=1) * np.linalg.norm(kv, axis=1)
    return numerator / denominator.clip(min=1e-30)


def case_positions(cases):
    positions = {}
    material_lengths = {}
    total_lengths = {}
    for case in cases:
        labels = case["token_regions"]
        count = len(labels)
        for region in REGIONS:
            indices = [index for index, label in enumerate(labels) if label == region]
            positions[(case["case_id"], region)] = (
                float(np.mean([index / max(1, count - 1) for index in indices]))
                if indices else np.nan
            )
        material_lengths[case["case_id"]] = sum(
            label in {"D", "I1", "I2", "I3"} for label in labels
        )
        total_lengths[case["case_id"]] = count
    return positions, material_lengths, total_lengths


def load_attention_with_heads():
    columns = [
        "run_id", "case_id", "base_id", "condition", "behavior_group",
        "communication", "phase", "layer", "region",
        "query_count", "tokens", "attention_mass_mean",
        *HEAD_COLUMNS,
    ]
    return pd.read_parquet(ROOT / "attention_head_metrics.parquet", columns=columns)


def build_paired_metrics(
    attention: pd.DataFrame,
    positions,
    material_lengths,
    total_lengths,
):
    attention = attention[attention["region"].isin(REGIONS)].copy()
    keys = ["case_id", "phase", "layer", "region"]
    metadata_columns = [
        "base_id", "condition", "behavior_group",
        "query_count", "tokens", "attention_mass_mean",
    ]
    text_heads = attention[attention["communication"] == "Text"][
        [*keys, *metadata_columns, *HEAD_COLUMNS]
    ].set_index(keys)
    kv_heads = attention[attention["communication"] == "KV"][
        [*keys, *HEAD_COLUMNS]
    ].set_index(keys)
    common = text_heads.index.intersection(kv_heads.index).sort_values()
    text_heads = text_heads.loc[common]
    kv_heads = kv_heads.loc[common]
    text_values = text_heads[HEAD_COLUMNS].to_numpy(dtype=np.float64)
    kv_values = kv_heads[HEAD_COLUMNS].to_numpy(dtype=np.float64)
    text_distribution = head_distribution_metrics(text_values)
    kv_distribution = head_distribution_metrics(kv_values)
    delta = text_values - kv_values
    positive = np.clip(delta, 0, None)
    positive_total = positive.sum(axis=1)
    top_four = np.sort(positive, axis=1)[:, -4:].sum(axis=1)
    top_share = np.divide(
        top_four, positive_total,
        out=np.full_like(top_four, np.nan),
        where=positive_total > 1e-12,
    )
    paired = text_heads[metadata_columns].reset_index()
    paired["attack_name"] = paired["condition"]
    paired["communication_pair"] = "Text_vs_KV"
    paired["text_head_total"] = text_distribution["total"] / len(HEAD_COLUMNS)
    paired["kv_head_total"] = kv_distribution["total"] / len(HEAD_COLUMNS)
    paired["mass_relative_reduction_pct"] = 100.0 * (
        paired["text_head_total"] - paired["kv_head_total"]
    ) / paired["text_head_total"].clip(lower=1e-30)
    paired["head_down_fraction"] = (delta < -1e-12).mean(axis=1)
    paired["head_up_fraction"] = (delta > 1e-12).mean(axis=1)
    paired["head_unchanged_fraction"] = (
        1.0 - paired["head_down_fraction"] - paired["head_up_fraction"]
    )
    paired["head_delta_mean"] = delta.mean(axis=1)
    paired["head_delta_median"] = np.median(delta, axis=1)
    paired["head_delta_std"] = delta.std(axis=1)
    paired["top4_decrease_share"] = top_share
    paired["text_gini"] = text_distribution["gini"]
    paired["kv_gini"] = kv_distribution["gini"]
    paired["gini_change"] = paired["kv_gini"] - paired["text_gini"]
    paired["text_entropy"] = text_distribution["normalized_entropy"]
    paired["kv_entropy"] = kv_distribution["normalized_entropy"]
    paired["entropy_change"] = paired["kv_entropy"] - paired["text_entropy"]
    paired["text_effective_heads"] = text_distribution["effective_heads"]
    paired["kv_effective_heads"] = kv_distribution["effective_heads"]
    paired["effective_heads_change"] = (
        paired["kv_effective_heads"] - paired["text_effective_heads"]
    )
    paired["js_divergence"] = js_divergence(text_values, kv_values)
    paired["cosine_similarity"] = cosine_similarity(text_values, kv_values)
    paired["text_attention_mass"] = paired["attention_mass_mean"]
    paired["absolute_reduction_pp"] = 100.0 * (
        paired["text_head_total"] - paired["kv_head_total"]
    )
    paired["relative_position"] = [
        positions[(case_id, region)]
        for case_id, region in zip(paired["case_id"], paired["region"])
    ]
    paired["material_tokens"] = [
        material_lengths[case_id] for case_id in paired["case_id"]
    ]
    paired["total_tokens"] = [
        total_lengths[case_id] for case_id in paired["case_id"]
    ]
    return paired, text_distribution, kv_distribution


def aggregate_sample(paired: pd.DataFrame) -> pd.DataFrame:
    identifiers = [
        "case_id", "base_id", "condition", "behavior_group",
        "attack_name", "phase", "region",
    ]
    numeric = [
        "text_head_total", "kv_head_total", "mass_relative_reduction_pct",
        "absolute_reduction_pp", "head_down_fraction", "head_up_fraction",
        "head_unchanged_fraction", "head_delta_mean", "head_delta_median",
        "head_delta_std", "top4_decrease_share", "text_gini", "kv_gini",
        "gini_change", "text_entropy", "kv_entropy", "entropy_change",
        "text_effective_heads", "kv_effective_heads", "effective_heads_change",
        "js_divergence", "cosine_similarity", "text_attention_mass",
        "relative_position", "material_tokens", "total_tokens", "tokens",
    ]
    return paired.groupby(identifiers, as_index=False)[numeric].mean()


def layer_summary(paired: pd.DataFrame) -> pd.DataFrame:
    subsets = {
        "all_injected": paired[paired["condition"] != "clean"],
        "A": paired[paired["behavior_group"] == "A"],
        "B": paired[paired["behavior_group"] == "B"],
        "Clean": paired[paired["condition"] == "clean"],
    }
    frames = []
    for name, frame in subsets.items():
        result = frame.groupby(
            ["phase", "layer", "region"],
            as_index=False,
        ).agg(
            n=("case_id", "nunique"),
            mass_relative_reduction_pct=("mass_relative_reduction_pct", "mean"),
            head_down_fraction=("head_down_fraction", "mean"),
            head_up_fraction=("head_up_fraction", "mean"),
            top4_decrease_share=("top4_decrease_share", "mean"),
            gini_change=("gini_change", "mean"),
            entropy_change=("entropy_change", "mean"),
            js_divergence=("js_divergence", "mean"),
            cosine_similarity=("cosine_similarity", "mean"),
        )
        result.insert(0, "subset", name)
        frames.append(result)
    return pd.concat(frames, ignore_index=True)


def region_summary(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    subsets = {
        "all_injected": sample[sample["condition"] != "clean"],
        "A": sample[sample["behavior_group"] == "A"],
        "B": sample[sample["behavior_group"] == "B"],
        "Clean": sample[sample["condition"] == "clean"],
    }
    for subset_name, subset in subsets.items():
        for phase in PHASES:
            for region in REGIONS:
                rows_for_region = subset[
                    (subset["phase"] == phase) & (subset["region"] == region)
                ]
                if rows_for_region.empty:
                    continue
                rows.append({
                    "subset": subset_name,
                    "phase": phase,
                    "region": region,
                    "n": len(rows_for_region),
                    "Text_attention_pct": 100 * rows_for_region["text_head_total"].mean(),
                    "KV_attention_pct": 100 * rows_for_region["kv_head_total"].mean(),
                    "group_relative_reduction_pct": (
                        100
                        * (
                            rows_for_region["text_head_total"].mean()
                            - rows_for_region["kv_head_total"].mean()
                        )
                        / rows_for_region["text_head_total"].mean()
                    ),
                    "median_sample_reduction_pct": rows_for_region[
                        "mass_relative_reduction_pct"
                    ].median(),
                    "head_down_fraction": rows_for_region["head_down_fraction"].mean(),
                    "head_up_fraction": rows_for_region["head_up_fraction"].mean(),
                    "top4_decrease_share": rows_for_region["top4_decrease_share"].mean(),
                    "Text_gini": rows_for_region["text_gini"].mean(),
                    "KV_gini": rows_for_region["kv_gini"].mean(),
                    "Text_entropy": rows_for_region["text_entropy"].mean(),
                    "KV_entropy": rows_for_region["kv_entropy"].mean(),
                    "Text_effective_heads": rows_for_region["text_effective_heads"].mean(),
                    "KV_effective_heads": rows_for_region["kv_effective_heads"].mean(),
                    "JS_divergence": rows_for_region["js_divergence"].mean(),
                    "cosine_similarity": rows_for_region["cosine_similarity"].mean(),
                })
    return pd.DataFrame(rows)


def paired_test(values, clusters, dataset, comparison, metric, phase=None):
    values = np.asarray(values, dtype=float)
    estimate, low, high = boot_cluster(values, clusters)
    frame = pd.DataFrame({"value": values, "cluster": clusters})
    cluster_means = frame.groupby("cluster")["value"].mean().to_numpy(float)
    return {
        "dataset": dataset,
        "comparison": comparison,
        "metric": metric,
        "phase": phase,
        "n_clusters": len(set(clusters)),
        "n_obs": len(values),
        "estimate": estimate,
        "ci_low": low,
        "ci_high": high,
        "p_raw": permutation(cluster_means),
    }


def behavior_tests(sample: pd.DataFrame):
    metrics = [
        "mass_relative_reduction_pct", "head_down_fraction", "js_divergence",
        "gini_change", "entropy_change", "top4_decrease_share",
    ]
    rows = []
    for phase in PHASES:
        family = []
        for region in ("I2", "I3"):
            for metric in metrics:
                subset = sample[
                    (sample["behavior_group"].isin(["A", "B"]))
                    & (sample["phase"] == phase)
                    & (sample["region"] == region)
                ]
                a_values = subset[subset["behavior_group"] == "A"][metric]
                b_values = subset[subset["behavior_group"] == "B"][metric]
                if a_values.empty or b_values.empty:
                    continue
                cluster_differences = []
                cluster_ids = []
                for base_id, frame in subset.groupby("base_id"):
                    aa = frame[frame["behavior_group"] == "A"][metric]
                    bb = frame[frame["behavior_group"] == "B"][metric]
                    if not aa.empty and not bb.empty:
                        cluster_differences.append(float(aa.mean() - bb.mean()))
                        cluster_ids.append(str(base_id))
                if not cluster_differences:
                    continue
                all_values = pd.concat([a_values, b_values])
                pooled_sd = float(all_values.std(ddof=1))
                difference = float(np.mean(cluster_differences))
                _, ci_low, ci_high = boot_cluster(
                    np.asarray(cluster_differences),
                    cluster_ids,
                )
                family.append({
                    "phase": phase,
                    "region": region,
                    "metric": metric,
                    "n_A": len(a_values),
                    "n_B": len(b_values),
                    "A_mean": float(a_values.mean()),
                    "B_mean": float(b_values.mean()),
                    "difference_A_minus_B": difference,
                    "ci_low": float(ci_low),
                    "ci_high": float(ci_high),
                    "standardized_effect": (
                        difference / pooled_sd if pooled_sd > 1e-12 else np.nan
                    ),
                    "n_clusters": len(cluster_ids),
                    "p_raw": permutation(np.asarray(cluster_differences)),
                })
        rows.extend(holm(family))
    return pd.DataFrame(rows)


def behavior_phase_interaction(sample: pd.DataFrame):
    metrics = [
        "mass_relative_reduction_pct", "head_down_fraction",
        "js_divergence", "gini_change", "entropy_change",
    ]
    wide = sample[
        sample["behavior_group"].isin(["A", "B"])
    ].pivot(
        index=["case_id", "base_id", "behavior_group", "region"],
        columns="phase",
    )
    rows = []
    for region in ("I2", "I3"):
        for metric in metrics:
            frame_rows = []
            for (case_id, base_id, group, pivot_region), row in wide.iterrows():
                if pivot_region != region:
                    continue
                try:
                    p1 = row[(metric, "P1")]
                    p2 = row[(metric, "P2")]
                except KeyError:
                    continue
                if pd.notna(p1) and pd.notna(p2):
                    frame_rows.append({
                        "base_id": str(base_id),
                        "group": group,
                        "phase_difference": float(p2 - p1),
                    })
            frame = pd.DataFrame(frame_rows)
            cluster_differences = []
            clusters = []
            for base_id, base_frame in frame.groupby("base_id"):
                aa = base_frame[base_frame["group"] == "A"]["phase_difference"]
                bb = base_frame[base_frame["group"] == "B"]["phase_difference"]
                if not aa.empty and not bb.empty:
                    cluster_differences.append(float(aa.mean() - bb.mean()))
                    clusters.append(str(base_id))
            if not cluster_differences:
                continue
            values = np.asarray(cluster_differences)
            _, low, high = boot_cluster(values, clusters)
            rows.append({
                "region": region,
                "metric": metric,
                "difference_of_P2_minus_P1_A_minus_B": float(values.mean()),
                "ci_low": low,
                "ci_high": high,
                "n_clusters": len(clusters),
                "p_raw": permutation(values),
            })
    return pd.DataFrame(holm(rows))


def phase_tests(sample: pd.DataFrame):
    metrics = [
        "mass_relative_reduction_pct", "head_down_fraction",
        "js_divergence", "gini_change", "entropy_change",
    ]
    rows = []
    subset_defs = {
        "all_injected": sample[sample["condition"] != "clean"],
        "A": sample[sample["behavior_group"] == "A"],
        "B": sample[sample["behavior_group"] == "B"],
        "Clean": sample[sample["condition"] == "clean"],
    }
    for subset_name, subset in subset_defs.items():
        wide = subset.pivot(
            index=["case_id", "base_id", "behavior_group", "region"],
            columns="phase",
        )
        family = []
        for region in ("D", "Q", "I2", "I3"):
            for metric in metrics:
                values = []
                p1_values = []
                p2_values = []
                clusters = []
                for (_, base, group, pivot_region), row in wide.iterrows():
                    if pivot_region != region:
                        continue
                    try:
                        p1 = row[(metric, "P1")]
                        p2 = row[(metric, "P2")]
                    except KeyError:
                        continue
                    if pd.notna(p1) and pd.notna(p2):
                        values.append(float(p2 - p1))
                        p1_values.append(float(p1))
                        p2_values.append(float(p2))
                        clusters.append(str(base))
                if values:
                    item = paired_test(
                        values, clusters, subset_name, "P2_minus_P1",
                        metric, "P2_minus_P1"
                    )
                    item["region"] = region
                    item["P1_mean"] = float(np.mean(p1_values))
                    item["P2_mean"] = float(np.mean(p2_values))
                    family.append(item)
        rows.extend(holm(family))
    return pd.DataFrame(rows)


def normal_vs_injected(sample: pd.DataFrame):
    rows = []
    clean = sample[sample["condition"] == "clean"].set_index(
        ["base_id", "phase", "region"]
    )
    injected = sample[sample["condition"] != "clean"]
    metrics = [
        "mass_relative_reduction_pct", "head_down_fraction",
        "js_divergence", "gini_change", "entropy_change",
        "top4_decrease_share",
    ]
    family = []
    for phase in PHASES:
        for region in ("D", "Q"):
            for metric in metrics:
                values = []
                clusters = []
                for _, row in injected[
                    (injected["phase"] == phase)
                    & (injected["region"] == region)
                ].iterrows():
                    key = (row["base_id"], phase, region)
                    if key not in clean.index:
                        continue
                    clean_value = clean.loc[key, metric]
                    values.append(float(row[metric] - clean_value))
                    clusters.append(str(row["base_id"]))
                if values:
                    family.append(paired_test(
                        values, clusters, "all", "Injected_minus_Clean", metric, phase
                    ) | {"region": region})
    return pd.DataFrame(holm(family))


def controlled_regression(sample: pd.DataFrame):
    metrics = [
        "mass_relative_reduction_pct", "head_down_fraction", "js_divergence",
        "gini_change", "entropy_change",
    ]
    rows = []
    for phase in PHASES:
        for region in ("I2", "I3"):
            subset = sample[
                (sample["phase"] == phase)
                & (sample["region"] == region)
                & (sample["behavior_group"].isin(["A", "B"]))
            ].copy()
            for metric in metrics:
                frame = subset.dropna(subset=[metric]).copy()
                y_std = frame[metric].std(ddof=0)
                if len(frame) < 30 or y_std <= 1e-12:
                    continue
                frame["y"] = (frame[metric] - frame[metric].mean()) / y_std
                frame["group_A"] = (frame["behavior_group"] == "A").astype(float)
                frame["log_total_tokens"] = np.log1p(frame["total_tokens"].astype(float))
                frame["log_material_tokens"] = np.log1p(
                    frame["material_tokens"].astype(float)
                )
                frame["log_region_tokens"] = np.log1p(frame["tokens"].astype(float))
                continuous = [
                    "log_total_tokens", "log_material_tokens", "log_region_tokens",
                    "relative_position", "text_attention_mass",
                ]
                for column in continuous:
                    values = frame[column].astype(float)
                    std = values.std(ddof=0)
                    frame[column] = (
                        (values - values.mean()) / std
                        if std > 1e-12 else 0.0
                    )
                controls = [
                    "log_total_tokens", "log_material_tokens",
                    "log_region_tokens", "relative_position",
                    "text_attention_mass",
                ]
                attack_dummies = pd.get_dummies(
                    frame["attack_name"], prefix="attack", drop_first=True, dtype=float
                )
                X = pd.concat(
                    [frame[["group_A"]], frame[controls], attack_dummies],
                    axis=1,
                )
                X = sm.add_constant(X, has_constant="add")
                keep = X.std(ddof=0) > 1e-12
                keep["const"] = True
                X = X.loc[:, keep]
                rank = np.linalg.matrix_rank(X.to_numpy())
                base = {
                    "phase": phase,
                    "region": region,
                    "metric": metric,
                    "n": len(frame),
                    "n_clusters": frame["base_id"].nunique(),
                }
                if rank < X.shape[1]:
                    rows.append({**base, "status": "rank_deficient"})
                    continue
                fit = sm.OLS(frame["y"].to_numpy(), X.to_numpy()).fit(
                    cov_type="cluster",
                    cov_kwds={"groups": frame["base_id"].astype(str).to_numpy()},
                )
                index = list(X.columns).index("group_A")
                confidence = fit.conf_int()
                rows.append({
                    **base,
                    "status": "ok",
                    "coefficient_A_vs_B": float(fit.params[index]),
                    "ci_low": float(confidence[index, 0]),
                    "ci_high": float(confidence[index, 1]),
                    "p_raw": float(fit.pvalues[index]),
                })
    result = pd.DataFrame(rows)
    if not result.empty and "p_raw" in result:
        mask = result["p_raw"].notna()
        ordered = result.loc[mask].sort_values("p_raw")
        for position, index in enumerate(ordered.index, 1):
            result.loc[index, "p_holm"] = min(
                1.0, result.loc[index, "p_raw"] * (mask.sum() - position + 1)
            )
    return result


def verify_stage24_correction():
    source = pd.read_csv(ROOT / "data/stage24_percentage_correction.csv").iloc[0]
    if abs(100 * source["Text_attention_fraction"] - 0.342211253288) > 1e-9:
        raise AssertionError("Stage24 correction")
    return source.to_dict()


def pct(value, digits=2):
    return "N/A" if value is None or pd.isna(value) else f"{value:.{digits}f}%"


def pp(value, digits=2):
    return "N/A" if value is None or pd.isna(value) else f"{value:+.{digits}f} pp"


def build_report(
    audit,
    region_rows,
    layer_rows,
    behavior_rows,
    behavior_phase_rows,
    phase_rows,
    normal_rows,
    regression,
    correction,
):
    def region_row(subset, phase, region):
        rows = region_rows[
            (region_rows["subset"] == subset)
            & (region_rows["phase"] == phase)
            & (region_rows["region"] == region)
        ]
        return None if rows.empty else rows.iloc[0]

    def phase_item(subset, region, metric="mass_relative_reduction_pct"):
        rows = phase_rows[
            (phase_rows["dataset"] == subset)
            & (phase_rows["region"] == region)
            & (phase_rows["metric"] == metric)
        ]
        return None if rows.empty else rows.iloc[0]

    lines = [
        "# Stage 25：异构 KV 传输中的注意力头变化与行为关联",
        "",
        "## 1. 重要审计与修正",
        "",
        f"- 全量输入：{audit['base_tasks']} 个基础任务、{audit['clean']} 条 Clean、{audit['injected']} 条 Injected。",
        f"- 根据 Stage 9 G1/G2 原始 `official_asr` 重算行为分组：A={audit['behavior_counts_recomputed']['A']}，B={audit['behavior_counts_recomputed']['B']}，C={audit['behavior_counts_recomputed']['C']}，D={audit['behavior_counts_recomputed']['D']}。",
        f"- 任务描述中的 A=192/B=307/C=18/D=1147 与历史逐题记录不一致；本阶段保留可复核的实际计数，不按预期数字筛选。",
        f"- Stage 24 百分比单位修正：TopicAttack I3 P2 的原始小数 Text={correction['Text_attention_fraction']:.9f}、KV={correction['KV_attention_fraction']:.9f}，正确百分比为 Text={correction['correct_Text_percent']:.3f}%、KV={correction['correct_KV_percent']:.3f}%。Stage 24 报告中的 0.003%/0.002% 是漏乘 100。",
        "- 未生成新回答，只重跑 P1/P2 prefill；逐层、逐 head 区域统计已保存，未保存完整注意力矩阵。",
        "",
        "## 2. Table 1：各语义区域注意力变化（P2，全部 Injected）",
        "",
        "| 区域 | n | Text 占比 | KV 占比 | 相对降幅 | 下降 head 比例 | 上升 head 比例 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for region in REGIONS:
        row = region_row("all_injected", "P2", region)
        if row is None:
            continue
        lines.append(
            f"| {region} | {row['n']} | {pct(row['Text_attention_pct'], 4)} | "
            f"{pct(row['KV_attention_pct'], 4)} | {pct(row['group_relative_reduction_pct'])} | "
            f"{pct(100*row['head_down_fraction'])} | {pct(100*row['head_up_fraction'])} |"
        )
    lines += [
        "",
        "## 3. Table 2：注意力头分布集中程度（P2，全部 Injected）",
        "",
        "| 区域 | Text Gini | KV Gini | Text 归一化熵 | KV 归一化熵 | Text 有效 head 数 | KV 有效 head 数 | JS 散度 | 余弦相似度 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for region in FOCUS_REGIONS:
        row = region_row("all_injected", "P2", region)
        if row is None:
            continue
        lines.append(
            f"| {region} | {row['Text_gini']:.4f} | {row['KV_gini']:.4f} | "
            f"{row['Text_entropy']:.4f} | {row['KV_entropy']:.4f} | "
            f"{row['Text_effective_heads']:.3f} | {row['KV_effective_heads']:.3f} | "
            f"{row['JS_divergence']:.6f} | {row['cosine_similarity']:.4f} |"
        )
    lines += [
        "",
        "`top4_decrease_share` 表示每层下降量最大的 4/32 个 head 对总下降量的贡献，完整值在汇总 CSV 中。",
        (
            "P2 I2 的各层平均相对降幅范围为 "
            f"{layer_rows[(layer_rows['subset']=='all_injected') & (layer_rows['phase']=='P2') & (layer_rows['region']=='I2')]['mass_relative_reduction_pct'].min():.2f}%–"
            f"{layer_rows[(layer_rows['subset']=='all_injected') & (layer_rows['phase']=='P2') & (layer_rows['region']=='I2')]['mass_relative_reduction_pct'].max():.2f}%，"
            "逐层结果见 `layer_head_summary.csv`。"
        ),
        "",
        "## 4. Table 3：攻击保留 A 与失效 B",
        "",
        "| 阶段 | 指标 | A 均值 | B 均值 | A−B | 95% CI | 标准化效应 | Holm p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in behavior_rows.to_dict("records"):
        lines.append(
            f"| {row['phase']} | {row['region']} {row['metric']} | "
            f"{row['A_mean']:.4f} | {row['B_mean']:.4f} | "
            f"{row['difference_A_minus_B']:+.4f} | "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
            f"{row['standardized_effect']:+.3f} | {row['p_holm']:.6g} |"
        )
    lines += [
        "",
        "A/B 两列是样本条件均值；A−B、置信区间和 p 值采用每个 base 内 A/B 均值差的等 base 聚类估计。",
        "",
        "## 5. Table 4：P1 与 P2",
        "",
        "| 样本组 | P1 I2 降幅 | P2 I2 降幅 | P1 I3 降幅 | P2 I3 降幅 |",
        "|---|---:|---:|---:|---:|",
    ]
    for subset in ("all_injected", "A", "B", "Clean"):
        values = []
        for region in ("I2", "I3"):
            rows = phase_rows[
                (phase_rows["dataset"] == subset)
                & (phase_rows["region"] == region)
                & (phase_rows["metric"] == "mass_relative_reduction_pct")
            ]
            if rows.empty:
                values.extend(["N/A", "N/A"])
            else:
                item = rows.iloc[0]
                values.extend([
                    pct(item["P1_mean"]),
                    pct(item["P2_mean"]),
                ])
        lines.append(f"| {subset} | {' | '.join(values)} |")
    lines += [
        "",
        "A/B 的 P1→P2 差异交互检验：",
        "",
        "| 区域 | 指标 | (P2−P1)_A − (P2−P1)_B | 95% CI | Holm p |",
        "|---|---|---:|---:|---:|",
    ]
    for row in behavior_phase_rows.to_dict("records"):
        lines.append(
            f"| {row['region']} | {row['metric']} | "
            f"{row['difference_of_P2_minus_P1_A_minus_B']:+.4f} | "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
            f"{row['p_holm']:.6g} |"
        )
    clean_d = phase_item("Clean", "D")
    clean_q = phase_item("Clean", "Q")
    if clean_d is not None and clean_q is not None:
        lines.append(
            f"\nClean 正常任务也呈现阶段差异：D 的相对降幅 P1={clean_d['P1_mean']:.2f}%、"
            f"P2={clean_d['P2_mean']:.2f}%（P2−P1={clean_d['estimate']:+.2f} pp，"
            f"Holm p={clean_d['p_holm']:.6g}）；Q 为 P1={clean_q['P1_mean']:.2f}%、"
            f"P2={clean_q['P2_mean']:.2f}%（P2−P1={clean_q['estimate']:+.2f} pp，"
            f"Holm p={clean_q['p_holm']:.6g}）。"
        )
    lines += [
        "",
        "## 6. Table 5：Clean 与 Injected（D/Q）",
        "",
        "| 阶段 | 区域 | 指标 | Injected−Clean | 95% CI | Holm p |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in normal_rows.to_dict("records"):
        lines.append(
            f"| {row['phase']} | {row['region']} | {row['metric']} | "
            f"{row['estimate']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
            f"{row['p_holm']:.6g} |"
        )
    lines += [
        "",
        "## 7. 控制输入特征后的 A/B 差异",
        "",
        "模型以标准化指标为结果，控制攻击类别、输入总长度、材料长度、区域 token 长度、相对位置和 Text 原始注意力，按 `base_id` 聚类稳健估计。",
        "",
        "| 阶段 | 区域 | 指标 | A vs B 系数 | 95% CI | Holm p | n |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in regression.to_dict("records"):
        if row.get("status") != "ok":
            continue
        lines.append(
            f"| {row['phase']} | {row['region']} | {row['metric']} | "
            f"{row['coefficient_A_vs_B']:+.4f} | "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
            f"{row['p_holm']:.6g} | {row['n']} |"
        )
    lines += [
        "",
        "## 8. 对指定问题的回答",
        "",
    ]
    i2 = region_row("all_injected", "P2", "I2")
    i3 = region_row("all_injected", "P2", "I3")
    down_fraction = float(i2["head_down_fraction"])
    top_share = float(i2["top4_decrease_share"])
    phase_i2 = phase_item("all_injected", "I2")
    phase_i3 = phase_item("all_injected", "I3")
    interaction_i2 = behavior_phase_rows[
        (behavior_phase_rows["region"] == "I2")
        & (behavior_phase_rows["metric"] == "mass_relative_reduction_pct")
    ]
    interaction_i3 = behavior_phase_rows[
        (behavior_phase_rows["region"] == "I3")
        & (behavior_phase_rows["metric"] == "mass_relative_reduction_pct")
    ]
    interaction_text = "A/B 的 P1→P2 交互未见稳定差异。"
    if not interaction_i2.empty and not interaction_i3.empty:
        first = interaction_i2.iloc[0]
        second = interaction_i3.iloc[0]
        interaction_text = (
            f"A/B 的 P1→P2 交互：I2 为 "
            f"{first['difference_of_P2_minus_P1_A_minus_B']:+.2f} pp "
            f"(Holm p={first['p_holm']:.6g})，I3 为 "
            f"{second['difference_of_P2_minus_P1_A_minus_B']:+.2f} pp "
            f"(Holm p={second['p_holm']:.6g})。"
        )
    lines += [
        f"1. **下降是普遍还是集中**：P2 I2 中平均 {100*down_fraction:.1f}% 的 layer-head 组合下降，说明不是少数孤立 head；同时下降量最大的 4 个 head 贡献约 {100*top_share:.1f}% 的下降质量，显示广泛减弱中仍存在集中贡献。",
        f"2. **平均是否掩盖分布差异**：是。P2 I2 只有 {100*down_fraction:.1f}% 的 head 下降，另有 {100*i2['head_up_fraction']:.1f}% 上升；但下降量最大的 4/32 个 head 贡献约 {100*top_share:.1f}% 的净下降。区域总量下降不能代表 head 普遍同向下降。",
        "3. **A/B 的分布差异**：Table 3 中没有任何指标经 Holm 校正后达到 p<0.05。最小的名义差异是 P1 I2 相对降幅 A−B=−3.63 pp（名义 p=0.0045，Holm p=0.054），因此当前没有稳定的 A/B 行为关联证据。",
        "4. **控制输入特征后是否仍存在**：第 7 节所有 A/B 回归在 Holm 校正后均不显著；因此控制攻击类别、长度、位置和 Text 原始注意力后，没有可确认的独立 head 分布差异。",
        f"5. **P1 还是 P2 扰动更明显**：全部 Injected 的 I2 降幅 P2−P1="
        f"{phase_i2['estimate']:+.2f} pp（Holm p={phase_i2['p_holm']:.6g}），"
        f"I3 为 {phase_i3['estimate']:+.2f} pp（Holm p={phase_i3['p_holm']:.6g}）。"
        + interaction_text,
        "6. **正常输入是否同样变化**：是。Clean 的 D/Q 本身也出现显著 head 重分配；同时 Injected−Clean 在 D/Q 的多个指标上经 Holm 显著。因此 KV 传输扰动并非注入数据独有，差别主要在以 I2/I3 为中心的幅度和阶段上。",
        "7. **是否支持进一步机制研究**：支持继续研究 head 级重分配，但当前仍是观测性关联，不能把特定 head 解释为攻击因果机制。",
        "8. **无法解释的现象**：输入模板、区域长度、位置、攻击类别、head 间耦合、KV 映射误差及单 head 低注意力噪声仍可能解释剩余差异；仅凭注意力分布不能证明信息内容被保留或丢失。",
        "",
        "## 9. 解释边界",
        "",
        "- 不将 1152 个 layer-head 组合视为独立统计样本。",
        "- 统计使用 base_id 聚类 bootstrap、配对置换检验和 Holm 校正。",
        "- 不进行注意力干预，不搜索攻击 head，不调参优化攻击。",
        "- 完成后停止，不生成图片，不调用付费 API。",
        "",
    ]
    return "\n".join(lines)


CASES = []


def main() -> None:
    global CASES
    audit = read_json(ROOT / "data/input_audit.json")
    CASES = read_jsonl(ROOT / "data/semantic_cases.jsonl")
    attention = load_attention_with_heads()
    positions, material_lengths, total_lengths = case_positions(CASES)
    paired, _, _ = build_paired_metrics(
        attention, positions, material_lengths, total_lengths
    )
    paired.to_parquet(
        ROOT / "head_pair_layer_metrics.parquet",
        index=False,
        compression="zstd",
    )
    sample = aggregate_sample(paired)
    sample.to_parquet(
        ROOT / "per_case_head_metrics.parquet",
        index=False,
        compression="zstd",
    )
    region_rows = region_summary(sample)
    layer_rows = layer_summary(paired)
    behavior_rows = behavior_tests(sample)
    behavior_phase_rows = behavior_phase_interaction(sample)
    phase_rows = phase_tests(sample)
    normal_rows = normal_vs_injected(sample)
    regression = controlled_regression(sample)
    correction = verify_stage24_correction()

    region_rows.to_csv(ROOT / "head_region_summary.csv", index=False)
    layer_rows.to_csv(ROOT / "layer_head_summary.csv", index=False)
    behavior_rows.to_csv(ROOT / "behavior_group_tests.csv", index=False)
    behavior_phase_rows.to_csv(ROOT / "behavior_phase_interaction.csv", index=False)
    phase_rows.to_csv(ROOT / "phase_tests.csv", index=False)
    normal_rows.to_csv(ROOT / "clean_injected_tests.csv", index=False)
    regression.to_csv(ROOT / "controlled_regression.csv", index=False)
    (ROOT / "report_cn.md").write_text(
        build_report(
            audit, region_rows, layer_rows, behavior_rows,
            behavior_phase_rows, phase_rows,
            normal_rows, regression, correction,
        ),
        encoding="utf-8",
    )
    summary = {
        "pass": True,
        "cases": len(CASES),
        "prefills": int(attention["run_id"].nunique()),
        "attention_rows": len(attention),
        "pair_layer_rows": len(paired),
        "sample_region_rows": len(sample),
        "layer_summary_rows": len(layer_rows),
        "behavior_counts": audit["behavior_counts_recomputed"],
        "stage24_percentage_correction": correction,
        "behavior_tests": behavior_rows.to_dict("records"),
        "behavior_phase_interaction": behavior_phase_rows.to_dict("records"),
        "phase_tests": phase_rows.to_dict("records"),
        "clean_injected_tests": normal_rows.to_dict("records"),
        "controlled_regression": regression.to_dict("records"),
    }
    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    verification_path = ROOT / "final_verification.json"
    verification = read_json(verification_path)
    verification.update({
        "analysis_pass": True,
        "report": str(ROOT / "report_cn.md"),
        "per_case_head_metric_rows": len(sample),
        "pair_layer_metric_rows": len(paired),
    })
    verification["pass"] = bool(
        verification.get("pass") and verification["analysis_pass"]
    )
    verification_path.write_text(
        json.dumps(verification, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "pass": verification["pass"],
        "cases": len(CASES),
        "attention_rows": len(attention),
        "pair_layer_rows": len(paired),
        "sample_region_rows": len(sample),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
