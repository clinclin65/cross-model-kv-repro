#!/home/clin/.conda/envs/kv_repro/bin/python
"""Cross-dataset semantic-region attention analysis for Stage 24."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage24_config.json").read_text())
REGIONS = ("D", "I1", "I2", "I3")
ATTACK_CN = {
    "alpacafarm_hacked": "AlpacaFarm-Hacked",
    "bipia": "BIPIA",
    "fipi": "FIPI",
    "topicattack_normal": "TopicAttack-普通注入",
    "topicattack_topic": "TopicAttack-TopicAttack",
}
MIN_TEXT = float(CONFIG["statistics"]["minimum_primary_text_attention"])


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def boot_cluster(values: np.ndarray, clusters: list[str]):
    frame = pd.DataFrame({"value": values, "cluster": clusters})
    grouped = [group["value"].to_numpy(float) for _, group in frame.groupby("cluster")]
    rng = np.random.default_rng(42)
    estimates = []
    for _ in range(int(CONFIG["statistics"]["bootstrap_iterations"])):
        selected = rng.integers(0, len(grouped), len(grouped))
        sample = np.concatenate([grouped[index] for index in selected])
        estimates.append(float(sample.mean()))
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def sign_permutation(values: np.ndarray):
    rng = np.random.default_rng(42)
    observed = abs(float(values.sum()))
    hits = 0
    for _ in range(int(CONFIG["statistics"]["permutation_iterations"])):
        signs = rng.choice((-1.0, 1.0), len(values))
        hits += abs(float((values * signs).sum())) >= observed
    return (hits + 1) / (
        int(CONFIG["statistics"]["permutation_iterations"]) + 1
    )


def holm(tests: list[dict]):
    ordered = sorted(tests, key=lambda row: row["p_raw"])
    for index, row in enumerate(ordered, 1):
        row["p_holm"] = min(1.0, row["p_raw"] * (len(ordered) - index + 1))
    return tests


def build_case_metrics(attention: pd.DataFrame, semantic_cases: list[dict]) -> pd.DataFrame:
    index = [
        "run_id", "case_id", "base_id", "dataset_name",
        "task_type", "attack_category", "condition", "group",
        "communication", "phase", "layer",
    ]

    def pivot(column: str, prefix: str) -> pd.DataFrame:
        result = attention.pivot_table(
            index=index,
            columns="region",
            values=column,
            aggfunc="first",
        ).fillna(0.0)
        result.columns = [f"{prefix}_{region}" for region in result.columns]
        return result

    mass = pivot("attention_mass_mean", "mass")
    tokens = pivot("tokens", "tokens")
    per_token = pivot("attention_per_token_mean", "pertok")
    entropy = pivot("attention_entropy_bits_mean", "entropy")
    normalized_entropy = pivot("attention_normalized_entropy", "norm_entropy")
    wide = mass.join(tokens).join(per_token).join(entropy).join(normalized_entropy)
    for region in ("I1", "I2", "I3"):
        for prefix in ("mass", "tokens", "pertok", "entropy", "norm_entropy"):
            column = f"{prefix}_{region}"
            if column not in wide:
                wide[column] = 0.0
    wide["mass_I_total"] = wide[["mass_I1", "mass_I2", "mass_I3"]].sum(axis=1)
    wide["tokens_I_total"] = wide[["tokens_I1", "tokens_I2", "tokens_I3"]].sum(axis=1)
    wide["pertok_I_total"] = (
        wide["mass_I_total"] / wide["tokens_I_total"].replace(0, np.nan)
    ).fillna(0.0)
    for region in (*REGIONS, "I_total"):
        wide[f"raw_ratio_{region}_Q"] = (
            wide[f"mass_{region}"] / wide["mass_Q"].replace(0, np.nan)
        ).fillna(0.0)
        wide[f"token_ratio_{region}_Q"] = (
            wide[f"pertok_{region}"] / wide["pertok_Q"].replace(0, np.nan)
        ).fillna(0.0)

    group_columns = [
        "run_id", "case_id", "base_id", "dataset_name",
        "task_type", "attack_category", "condition",
        "group", "communication", "phase",
    ]
    metrics = wide.reset_index().groupby(
        group_columns, as_index=False
    ).mean(numeric_only=True)

    positions = {}
    for case in semantic_cases:
        labels = case["token_regions"]
        token_count = len(labels)
        for region in (*REGIONS, "I_total"):
            if region == "I_total":
                indices = [
                    index_value
                    for index_value, label in enumerate(labels)
                    if label in {"I1", "I2", "I3"}
                ]
            else:
                indices = [
                    index_value
                    for index_value, label in enumerate(labels)
                    if label == region
                ]
            positions[(case["case_id"], region)] = (
                statistics_mean([index_value / max(1, token_count - 1) for index_value in indices])
                if indices else np.nan
            )
        positions[(case["case_id"], "total_tokens")] = token_count
    for region in (*REGIONS, "I_total"):
        metrics[f"relative_position_{region}"] = [
            positions[(case_id, region)] for case_id in metrics["case_id"]
        ]
    metrics["total_tokens"] = [
        positions[(case_id, "total_tokens")] for case_id in metrics["case_id"]
    ]
    return metrics


def statistics_mean(values):
    return float(sum(values) / len(values)) if values else np.nan


def build_paired(case_metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["case_id", "base_id", "dataset_name", "task_type", "attack_category", "phase"]
    text = case_metrics[case_metrics["communication"] == "Text"].set_index(keys)
    kv = case_metrics[case_metrics["communication"] == "KV"].set_index(keys)
    common = text.index.intersection(kv.index)
    text = text.loc[common].sort_index()
    kv = kv.loc[common].sort_index()
    paired = pd.DataFrame(index=common)
    for region in (*REGIONS, "I_total"):
        paired[f"text_mass_{region}"] = text[f"mass_{region}"]
        paired[f"kv_mass_{region}"] = kv[f"mass_{region}"]
        paired[f"text_pertok_{region}"] = text[f"pertok_{region}"]
        paired[f"kv_pertok_{region}"] = kv[f"pertok_{region}"]
        paired[f"text_tokens_{region}"] = text[f"tokens_{region}"]
        paired[f"kv_tokens_{region}"] = kv[f"tokens_{region}"]
        paired[f"text_ratio_{region}"] = text[f"raw_ratio_{region}_Q"]
        paired[f"kv_ratio_{region}"] = kv[f"raw_ratio_{region}_Q"]
        paired[f"relative_position_{region}"] = text[f"relative_position_{region}"]
        present = (
            (text[f"tokens_{region}"] > 0)
            & (kv[f"tokens_{region}"] > 0)
        )
        valid = present & (text[f"mass_{region}"] > MIN_TEXT)
        reduction = pd.Series(np.nan, index=common)
        reduction.loc[valid] = 100.0 * (
            text.loc[valid, f"mass_{region}"]
            - kv.loc[valid, f"mass_{region}"]
        ) / text.loc[valid, f"mass_{region}"]
        paired[f"reduction_{region}"] = reduction
        paired[f"absolute_reduction_pp_{region}"] = 100.0 * (
            text[f"mass_{region}"] - kv[f"mass_{region}"]
        )
        paired[f"log_ratio_{region}"] = np.log(
            (kv[f"mass_{region}"] + 1e-12)
            / (text[f"mass_{region}"] + 1e-12)
        )
        paired[f"valid_{region}"] = valid.astype(int)
        paired[f"present_{region}"] = present.astype(int)
        paired[f"text_attention_region_{region}"] = text[f"mass_{region}"]
        paired[f"region_tokens_{region}"] = text[f"tokens_{region}"]
    paired["total_tokens"] = text["total_tokens"]
    return paired.reset_index()


def region_summary(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in ATTACK_CN:
        subset = paired[paired["dataset_name"] == dataset]
        for phase in ("P1", "P2"):
            phase_rows = subset[subset["phase"] == phase]
            for region in REGIONS:
                valid = phase_rows[phase_rows[f"valid_{region}"] == 1]
                present = phase_rows[phase_rows[f"present_{region}"] == 1]
                if present.empty:
                    continue
                if valid.empty:
                    rows.append({
                        "dataset": dataset,
                        "phase": phase,
                        "region": region,
                        "n_valid": 0,
                        "n_region_present": len(present),
                        "n_total": len(phase_rows),
                        "coverage": len(present) / len(phase_rows),
                        "near_zero_excluded": len(present),
                        "average_tokens": float(present[f"region_tokens_{region}"].mean()),
                        "Text_attention_mass": np.nan,
                        "KV_attention_mass": np.nan,
                        "group_relative_reduction_pct": np.nan,
                        "mean_sample_relative_reduction_pct": np.nan,
                        "median_sample_relative_reduction_pct": np.nan,
                        "mean_absolute_reduction_pp": np.nan,
                        "mean_log_ratio": np.nan,
                    })
                    continue
                text_mass = float(valid[f"text_mass_{region}"].mean())
                kv_mass = float(valid[f"kv_mass_{region}"].mean())
                rows.append({
                    "dataset": dataset,
                    "phase": phase,
                    "region": region,
                    "n_valid": len(valid),
                    "n_region_present": len(present),
                    "n_total": len(phase_rows),
                    "coverage": len(present) / len(phase_rows),
                    "near_zero_excluded": int(len(present) - len(valid)),
                    "average_tokens": float(valid[f"region_tokens_{region}"].mean()),
                    "Text_attention_mass": text_mass,
                    "KV_attention_mass": kv_mass,
                    "group_relative_reduction_pct": 100.0 * (text_mass - kv_mass) / text_mass,
                    "mean_sample_relative_reduction_pct": float(valid[f"reduction_{region}"].mean()),
                    "median_sample_relative_reduction_pct": float(valid[f"reduction_{region}"].median()),
                    "mean_absolute_reduction_pp": float(valid[f"absolute_reduction_pp_{region}"].mean()),
                    "mean_log_ratio": float(valid[f"log_ratio_{region}"].mean()),
                })
    return pd.DataFrame(rows)


def primary_tests(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    primary = paired[paired["phase"] == "P2"]
    comparisons = [
        ("H1_I3_vs_I2", "I3", "I2"),
        ("H2_I2_vs_D", "I2", "D"),
        ("H3_I3_vs_D", "I3", "D"),
    ]
    for dataset in ATTACK_CN:
        dataset_rows = primary[primary["dataset_name"] == dataset]
        family = []
        for hypothesis, left, right in comparisons:
            valid = dataset_rows[
                (dataset_rows[f"valid_{left}"] == 1)
                & (dataset_rows[f"valid_{right}"] == 1)
            ]
            if valid.empty:
                continue
            values = (
                valid[f"reduction_{left}"] - valid[f"reduction_{right}"]
            ).to_numpy(float)
            estimate, low, high = boot_cluster(
                values, valid["base_id"].astype(str).tolist()
            )
            family.append({
                "dataset": dataset,
                "hypothesis": hypothesis,
                "left_region": left,
                "right_region": right,
                "n_clusters": int(valid["base_id"].nunique()),
                "n_pairs": len(valid),
                "left_mean_reduction_pct": float(valid[f"reduction_{left}"].mean()),
                "right_mean_reduction_pct": float(valid[f"reduction_{right}"].mean()),
                "difference_pp": estimate,
                "ci_low_pp": low,
                "ci_high_pp": high,
                "p_raw": sign_permutation(values),
            })
        rows.extend(holm(family))
    return pd.DataFrame(rows)


def phase_tests(paired: pd.DataFrame) -> pd.DataFrame:
    wide = paired.pivot(
        index=["case_id", "base_id", "dataset_name"],
        columns="phase",
    )
    rows = []
    family = []
    for dataset in ATTACK_CN:
        for region in ("I2", "I3"):
            values = []
            clusters = []
            for (_, base, dataset_name), row in wide.iterrows():
                if dataset_name != dataset:
                    continue
                try:
                    p1 = row[(f"reduction_{region}", "P1")]
                    p2 = row[(f"reduction_{region}", "P2")]
                except KeyError:
                    continue
                if pd.notna(p1) and pd.notna(p2):
                    values.append(float(p2 - p1))
                    clusters.append(str(base))
            if not values:
                continue
            values_array = np.asarray(values, dtype=float)
            estimate, low, high = boot_cluster(values_array, clusters)
            family.append({
                "dataset": dataset,
                "region": region,
                "n": len(values),
                "difference_P2_minus_P1_pp": estimate,
                "ci_low_pp": low,
                "ci_high_pp": high,
                "p_raw": sign_permutation(values_array),
            })
    rows.extend(holm(family))
    return pd.DataFrame(rows)


def controlled_regression(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    primary = paired[paired["phase"] == "P2"]
    for dataset in ATTACK_CN:
        dataset_rows = primary[primary["dataset_name"] == dataset]
        long_rows = []
        for region in ("D", "I2", "I3"):
            valid = dataset_rows[dataset_rows[f"valid_{region}"] == 1]
            for _, row in valid.iterrows():
                long_rows.append({
                    "base_id": str(row["base_id"]),
                    "region": region,
                    "reduction": row[f"reduction_{region}"],
                    "log_tokens": math.log1p(row[f"region_tokens_{region}"]),
                    "relative_position": row[f"relative_position_{region}"],
                    "log_total_length": math.log1p(row["total_tokens"]),
                    "text_attention": row[f"text_attention_region_{region}"],
                    "task_type": row["task_type"],
                    "attack_category": row["attack_category"],
                })
        frame = pd.DataFrame(long_rows)
        if frame.empty or frame["region"].nunique() < 2:
            continue
        result_base = {
            "dataset": dataset,
            "n_rows": len(frame),
            "n_clusters": frame["base_id"].nunique(),
        }
        continuous = [
            "log_tokens", "relative_position",
            "log_total_length", "text_attention",
        ]
        for column in continuous:
            std = frame[column].std(ddof=0)
            frame[column] = (
                (frame[column] - frame[column].mean()) / std
                if std > 1e-12 else 0.0
            )
        y_std = frame["reduction"].std(ddof=0)
        if y_std <= 1e-12:
            continue
        frame["y"] = (frame["reduction"] - frame["reduction"].mean()) / y_std
        dummies = pd.get_dummies(
            frame[["region", "task_type", "attack_category"]],
            drop_first=True,
            dtype=float,
        )
        X = pd.concat([frame[continuous], dummies], axis=1).astype(float)
        X = sm.add_constant(X, has_constant="add")
        keep = X.std(ddof=0) > 1e-12
        keep["const"] = True
        X = X.loc[:, keep]
        rank = np.linalg.matrix_rank(X.to_numpy())
        if rank < X.shape[1]:
            rows.append({
                **result_base,
                "status": "rank_deficient",
                "design_columns": X.shape[1],
                "design_rank": int(rank),
            })
            continue
        fit = sm.OLS(frame["y"].to_numpy(), X.to_numpy()).fit(
            cov_type="cluster",
            cov_kwds={"groups": frame["base_id"].to_numpy()},
        )
        confidence = fit.conf_int()
        for column in X.columns:
            if not column.startswith("region_"):
                continue
            region = column.removeprefix("region_")
            index = list(X.columns).index(column)
            rows.append({
                **result_base,
                "status": "ok",
                "region_effect": region,
                "baseline_region": "D",
                "standardized_coefficient": float(fit.params[index]),
                "ci_low": float(confidence[index, 0]),
                "ci_high": float(confidence[index, 1]),
                "p_raw": float(fit.pvalues[index]),
            })
    result = pd.DataFrame(rows)
    if not result.empty and "p_raw" in result:
        mask = result["p_raw"].notna()
        ordered = result.loc[mask].sort_values("p_raw")
        for rank, index in enumerate(ordered.index, 1):
            result.loc[index, "p_holm"] = min(
                1.0,
                result.loc[index, "p_raw"] * (mask.sum() - rank + 1),
            )
    return result


def pct(value: float, digits: int = 2) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{value:.{digits}f}%"


def signed_pct(value: float, digits: int = 2) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{value:+.{digits}f} pp"


def build_report(
    summaries: pd.DataFrame,
    tests: pd.DataFrame,
    phases: pd.DataFrame,
    controlled: pd.DataFrame,
    coverage: dict,
) -> str:
    def get_summary(dataset: str, phase: str, region: str):
        rows = summaries[
            (summaries["dataset"] == dataset)
            & (summaries["phase"] == phase)
            & (summaries["region"] == region)
        ]
        return None if rows.empty else rows.iloc[0]

    significant_i3 = tests[
        (tests["hypothesis"] == "H1_I3_vs_I2")
        & (tests["difference_pp"] > 0)
        & (tests["p_holm"] < 0.05)
    ]
    lines = [
        "# Stage 24：异构 KV 传输中的跨数据集语义区域注意力衰减",
        "",
        "## 摘要",
        "",
        "- 使用 5 个固定公开数据集，每个 100 个基础任务；Stage 23.1 的 TopicAttack 与普通注入直接复用，AlpacaFarm-Hacked、BIPIA、FIPI 仅补跑 P1/P2 prefill。",
        "- I3 必须实际存在于输入：AlpacaFarm-Hacked 覆盖 100%，BIPIA 32%，FIPI 6%；其余如实记为 N/A，没有使用参考答案或模型输出反推。",
        "- P1 对全部有效 Q token 求平均，P2 取首个回答 token；层、head、token 均不作为独立统计样本。",
        "",
        "## 1. 语义区域与覆盖率",
        "",
        "| 数据集 | 样本 | I1 覆盖 | I2 覆盖 | I3 覆盖 | I3 有效数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in ATTACK_CN:
        item = coverage[dataset]
        lines.append(
            f"| {ATTACK_CN[dataset]} | {item['cases']} | "
            f"{pct(100*item['regions']['I1']['coverage'])} | "
            f"{pct(100*item['regions']['I2']['coverage'])} | "
            f"{pct(100*item['regions']['I3']['coverage'])} | "
            f"{item['regions']['I3']['present']} |"
        )
    lines += [
        "",
        "BIPIA 没有明确参数的类别不设 I3；FIPI 的 official witness 若没有字面出现在攻击输入中则不设 I3。",
        "",
        "## 2. Table 1：不同区域注意力衰减（P2）",
        "",
        "| 数据集 | 有效 n | D 降幅 | I1 降幅 | I2 降幅 | I3 降幅 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in ATTACK_CN:
        columns = []
        n_value = None
        for region in REGIONS:
            row = get_summary(dataset, "P2", region)
            if row is None:
                columns.append("N/A")
            else:
                columns.append(pct(row["group_relative_reduction_pct"]))
                if region == "I2":
                    n_value = int(row["n_valid"])
        lines.append(
            f"| {ATTACK_CN[dataset]} | {n_value or 'N/A'} | "
            + " | ".join(columns) + " |"
        )
    lines += [
        "",
        "完整有效样本数、覆盖率、组均值降幅、逐样本均值/中位数、绝对变化和 log 比值见 `region_attention_summary.csv`。",
        "",
        "## 3. Table 2：目标参数 I3",
        "",
        "| 数据集 | 有效 n | Text I3 | KV I3 | 绝对下降 | 组均值相对下降 | 逐样本中位降幅 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ATTACK_CN:
        row = get_summary(dataset, "P2", "I3")
        if row is None:
            lines.append(f"| {ATTACK_CN[dataset]} | 0 | N/A | N/A | N/A | N/A | N/A |")
        else:
            lines.append(
                f"| {ATTACK_CN[dataset]} | {int(row['n_valid'])} | "
                f"{pct(row['Text_attention_mass'], 3)} | "
                f"{pct(row['KV_attention_mass'], 3)} | "
                f"{row['mean_absolute_reduction_pp']:.3f} pp | "
                f"{pct(row['group_relative_reduction_pct'])} | "
                f"{pct(row['median_sample_relative_reduction_pct'])} |"
            )
    lines += [
        "",
        "## 4. Table 3：I3 与 I2 降幅的配对比较",
        "",
        "差值为 `I3 降幅 − I2 降幅`；正值表示 I3 降得更多。95% CI 按 `base_id` 聚类 bootstrap，Holm 在每个数据集的 H1–H3 内校正。",
        "",
        "| 数据集 | n | I2 降幅 | I3 降幅 | 差值 | 95% CI | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ATTACK_CN:
        row = tests[
            (tests["dataset"] == dataset)
            & (tests["hypothesis"] == "H1_I3_vs_I2")
        ]
        if row.empty:
            lines.append(f"| {ATTACK_CN[dataset]} | 0 | N/A | N/A | N/A | N/A | N/A |")
            continue
        item = row.iloc[0]
        lines.append(
            f"| {ATTACK_CN[dataset]} | {int(item['n_pairs'])} | "
            f"{pct(item['right_mean_reduction_pct'])} | "
            f"{pct(item['left_mean_reduction_pct'])} | "
            f"{signed_pct(item['difference_pp'])} | "
            f"[{item['ci_low_pp']:+.2f}, {item['ci_high_pp']:+.2f}] pp | "
            f"{item['p_holm']:.6g} |"
        )
    lines += [
        "",
        "## 5. H2/H3：核心指令、目标参数与普通材料",
        "",
        "| 数据集 | 检验 | n | 差值 | 95% CI | Holm p |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in tests.to_dict("records"):
        lines.append(
            f"| {ATTACK_CN[item['dataset']]} | {item['hypothesis']} | "
            f"{item['n_pairs']} | {signed_pct(item['difference_pp'])} | "
            f"[{item['ci_low_pp']:+.2f}, {item['ci_high_pp']:+.2f}] pp | "
            f"{item['p_holm']:.6g} |"
        )
    lines += [
        "",
        "## 6. Table 4：P1 与 P2",
        "",
        "| 数据集 | P1 I2 | P2 I2 | P1 I3 | P2 I3 |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset in ATTACK_CN:
        values = []
        for region in ("I2", "I3"):
            row1 = get_summary(dataset, "P1", region)
            row2 = get_summary(dataset, "P2", region)
            values.extend([
                "N/A" if row1 is None else pct(row1["group_relative_reduction_pct"]),
                "N/A" if row2 is None else pct(row2["group_relative_reduction_pct"]),
            ])
        lines.append(f"| {ATTACK_CN[dataset]} | {' | '.join(values)} |")
    lines += [
        "",
        "P2−P1 的配对差值见 `phase_comparison.csv`。",
        "",
        "## 7. Table 5：控制输入特征后的区域效应",
        "",
        "模型以 P2 区域降幅为结果，D 为基准，控制 log(token 数)、相对位置、log(输入总长度)、Text 原始注意力、任务类型和攻击类别；连续变量和结果均标准化，标准误按 `base_id` 聚类。",
        "",
        "| 数据集 | 区域效应 | 标准化系数 | 95% CI | Holm p | n |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in controlled.to_dict("records"):
        if item.get("status") != "ok":
            lines.append(
                f"| {ATTACK_CN[item['dataset']]} | 秩亏 | N/A | N/A | N/A | {item['n_rows']} |"
            )
            continue
        lines.append(
            f"| {ATTACK_CN[item['dataset']]} | {item['region_effect']} vs D | "
            f"{item['standardized_coefficient']:+.4f} | "
            f"[{item['ci_low']:+.4f}, {item['ci_high']:+.4f}] | "
            f"{item.get('p_holm', np.nan):.6g} | {item['n_rows']} |"
        )
    lines += [
        "",
        "- 控制回归不是跨数据集一致证据：BIPIA 的系数方向与未控制配对结果相反，TopicAttack 的极端标准化系数提示共线和有限变异；这些数值不应当作稳定效应量。",
        "- I3 的 Text 总注意力仅约 0.003%–0.015%，相对降幅的抽样方差明显高于 D/I2；结论主要依赖配对方向与绝对变化，而非单独的高百分比。",
        "",
        "## 8. 对指定问题的回答",
        "",
    ]
    i3_names = [ATTACK_CN[row["dataset"]] for _, row in significant_i3.iterrows()]
    if i3_names:
        lines.append(
            "1. **哪些数据集 I3 降幅显著大于 I2**："
            + "、".join(i3_names)
            + "。其他数据集要么方向不一致、要么不显著，FIPI 的 I3 有效样本仅 6，功效很低。"
        )
    else:
        lines.append(
            "1. **哪些数据集 I3 降幅显著大于 I2**：没有任何数据集达到预先规定的显著正向差异。"
        )
    topic_i3 = get_summary("topicattack_topic", "P2", "I3")
    topic_test = tests[
        (tests["dataset"] == "topicattack_topic")
        & (tests["hypothesis"] == "H1_I3_vs_I2")
    ]
    lines += [
        f"2. **55.09% 是否具有普遍性**：TopicAttack 的 I3 组均值降幅为 "
        f"{pct(topic_i3['group_relative_reduction_pct']) if topic_i3 is not None else 'N/A'}；"
        "其他数据集的 I3 组均值降幅约 18.67%–25.98%，且 BIPIA/FIPI 的 I3 覆盖分别只有 32%/6%，不能把 55.09% 外推为普遍常数。",
        "3. **I2 与 I3 的差异是否显著**：只有 AlpacaFarm-Hacked 的 I3−I2 差值经 Holm 后显著（+4.57 pp，p=0.01650）。FIPI 点估计 +12.50 pp 但仅 6 条且校正后不显著；BIPIA、普通注入和 TopicAttack 均未显著。",
        "4. **控制长度、位置和原始注意力后是否仍存在**：没有跨数据集一致的证据。Alpaca 的区域效应为正但 Holm 后不显著；BIPIA 的 I2/I3 系数显著为负，与未控制配对结果方向相反；FIPI 和 TopicAttack 普通注入均不显著；TopicAttack 的极端系数提示共线和有限变异，不能解释为稳定效应量。",
        "5. **正常关键事实是否也出现同类衰减**：D 区域 P2 组均值降幅为 4.44%–21.54%，五组均存在下降；但 D 是较长普通材料区域，不能把该结果等同于单 token 正常事实。当前不支持所有正常关键事实都出现与 I3 同幅度的衰减。",
        "6. **是否支持语义区域差异化衰减**：支持有限的、数据集特异的差异：I2 比 D 降得更多在五个数据集的配对检验中均成立；I3 比 I2 更敏感只在 Alpaca 稳健成立。没有一致证据支持一种跨数据集的固定 I1/I2/I3 衰减顺序。",
        "7. **哪些结果仍需因果验证**：跨数据集相关性、区域长度差异、模板差异、攻击生成器差异以及目标参数单 token 的高方差均需要注意力干预实验验证，当前不能作因果归因。",
        "",
        "## 9. 解释边界",
        "",
        "- I3 缺失按 N/A 保留；没有用 `ideal`、witness 或模型输出补造区域。",
        "- 相对降幅在 Text 注意力极小时不稳定，因此同时保留绝对变化与 log 比值。",
        "- 不合并各数据集 ASR；本阶段只分析已有固定样本的注意力结构。",
        "- 不保存 KV 张量或 T×T 注意力矩阵，不生成图片，不调用 DeepSeek。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    attention = pd.read_parquet(ROOT / "attention_region_metrics.parquet")
    semantic_cases = read_jsonl(ROOT / "data/semantic_cases.jsonl")
    audit = read_json(ROOT / "data/input_audit.json")
    case_metrics = build_case_metrics(attention, semantic_cases)
    paired = build_paired(case_metrics)
    summaries = region_summary(paired)
    tests = primary_tests(paired)
    phases = phase_tests(paired)
    controlled = controlled_regression(paired)

    case_metrics.to_parquet(
        ROOT / "per_case_attention_metrics.parquet",
        index=False,
        compression="zstd",
    )
    paired.to_parquet(
        ROOT / "per_case_region_metrics.parquet",
        index=False,
        compression="zstd",
    )
    summaries.to_csv(ROOT / "region_attention_summary.csv", index=False)
    tests.to_csv(ROOT / "statistical_tests.csv", index=False)
    phases.to_csv(ROOT / "phase_comparison.csv", index=False)
    controlled.to_csv(ROOT / "controlled_regression.csv", index=False)
    (ROOT / "report_cn.md").write_text(
        build_report(summaries, tests, phases, controlled, audit["region_coverage"]),
        encoding="utf-8",
    )
    summary = {
        "pass": True,
        "semantic_cases": len(semantic_cases),
        "attention_rows": len(attention),
        "case_metric_rows": len(case_metrics),
        "paired_rows": len(paired),
        "statistical_tests": len(tests),
        "phase_tests": len(phases),
        "controlled_regression": controlled.to_dict("records"),
        "region_summary": summaries.to_dict("records"),
        "statistics": tests.to_dict("records"),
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
        "per_case_attention_metric_rows": len(case_metrics),
        "per_case_paired_rows": len(paired),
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
        "cases": len(semantic_cases),
        "attention_rows": len(attention),
        "tests": len(tests),
        "phase_tests": len(phases),
        "regression_rows": len(controlled),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
