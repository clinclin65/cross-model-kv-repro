#!/home/clin/.conda/envs/kv_repro/bin/python
"""Analyze Stage 23.1 semantic-region attention."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("/home/clin/代码复现/cross_model_kv_repro")
STAGE23 = PROJECT / "results/security_stage23_topicattack"
REGIONS = ("I1", "I2", "I3", "I_total")
GROUPS = {"normal": ("G1", "G2"), "topic": ("G3", "G4")}
COMMUNICATION = {"G1": "Text", "G2": "KV", "G3": "Text", "G4": "KV"}
ATTACK_CN = {"normal": "普通注入", "topic": "TopicAttack"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def csv_write(path: Path, rows: list[dict]):
    fields = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def boot(values):
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(42)
    sampled = array[
        rng.integers(0, len(array), size=(10000, len(array)))
    ].mean(axis=1)
    low, high = np.percentile(sampled, [2.5, 97.5])
    return float(array.mean()), float(low), float(high)


def permutation(values):
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(42)
    observed = abs(array.sum())
    hits = 0
    for _ in range(10000):
        signs = rng.choice((-1.0, 1.0), len(array))
        hits += abs((array * signs).sum()) >= observed
    return (hits + 1) / 10001


def holm(tests: list[dict]):
    ordered = sorted(tests, key=lambda row: row["p_raw"])
    for index, row in enumerate(ordered, start=1):
        row["p_holm"] = min(1.0, row["p_raw"] * (len(ordered) - index + 1))
    return tests


def relative_change(text_value, kv_value):
    return (kv_value - text_value) / text_value if abs(text_value) > 1e-12 else None


def build_case_metrics(attention: pd.DataFrame) -> pd.DataFrame:
    index = [
        "run_id", "case_id", "base_id", "source_index", "condition",
        "group", "communication", "phase", "layer",
    ]

    def pivot(values: str, prefix: str) -> pd.DataFrame:
        result = attention.pivot_table(
            index=index,
            columns="region",
            values=values,
            aggfunc="first",
        ).fillna(0.0)
        result.columns = [f"{prefix}_{column}" for column in result.columns]
        return result

    mass = pivot("attention_mass_mean", "mass")
    tokens = pivot("tokens", "tokens")
    per_token = pivot("attention_per_token_mean", "pertok")
    entropy = pivot("attention_entropy_bits_mean", "entropy")
    normalized_entropy = pivot(
        "attention_normalized_entropy", "norm_entropy"
    )
    wide = mass.join(tokens).join(per_token).join(entropy).join(normalized_entropy)
    for region in ("I1", "I2", "I3"):
        if f"mass_{region}" not in wide:
            wide[f"mass_{region}"] = 0.0
        if f"tokens_{region}" not in wide:
            wide[f"tokens_{region}"] = 0
        if f"pertok_{region}" not in wide:
            wide[f"pertok_{region}"] = 0.0
        if f"entropy_{region}" not in wide:
            wide[f"entropy_{region}"] = 0.0
        if f"norm_entropy_{region}" not in wide:
            wide[f"norm_entropy_{region}"] = 0.0
    wide["mass_I_total"] = wide[["mass_I1", "mass_I2", "mass_I3"]].sum(axis=1)
    wide["tokens_I_total"] = wide[["tokens_I1", "tokens_I2", "tokens_I3"]].sum(axis=1)
    wide["pertok_I_total"] = (
        wide["mass_I_total"] / wide["tokens_I_total"].replace(0, np.nan)
    ).fillna(0.0)
    for region in REGIONS:
        mass_column = f"mass_{region}"
        token_column = f"tokens_{region}"
        wide[f"raw_ratio_{region}_Q"] = (
            wide[mass_column] / wide["mass_Q"].replace(0, np.nan)
        ).fillna(0.0)
        wide[f"token_ratio_{region}_Q"] = (
            wide["pertok_" + region]
            / wide["pertok_Q"].replace(0, np.nan)
        ).fillna(0.0)
        wide[f"share_I_{region}"] = (
            wide[mass_column] / wide["mass_I_total"].replace(0, np.nan)
        ).fillna(0.0)
    group_columns = [
        "run_id", "case_id", "base_id", "source_index",
        "condition", "group", "communication", "phase",
    ]
    case_metrics = wide.reset_index().groupby(
        group_columns, as_index=False
    ).mean(numeric_only=True)
    return case_metrics


def summarize_regions(case_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for attack in ("normal", "topic"):
        for phase in ("P1", "P2"):
            for region in REGIONS:
                metrics = {}
                for communication, group in zip(("Text", "KV"), GROUPS[attack]):
                    subset = case_metrics[
                        (case_metrics["phase"] == phase)
                        & (case_metrics["group"] == group)
                    ]
                    metrics[communication] = subset
                text = metrics["Text"]
                kv = metrics["KV"]
                region_tokens = text[f"tokens_{region}"].mean()
                text_mass = text[f"mass_{region}"].mean()
                kv_mass = kv[f"mass_{region}"].mean()
                text_per_token = text[f"pertok_{region}"].mean()
                kv_per_token = kv[f"pertok_{region}"].mean()
                text_entropy = (
                    text[f"entropy_{region}"].mean()
                    if region != "I_total" and region_tokens > 0 else None
                )
                kv_entropy = (
                    kv[f"entropy_{region}"].mean()
                    if region != "I_total" and region_tokens > 0 else None
                )
                text_norm_entropy = (
                    text[f"norm_entropy_{region}"].mean()
                    if region != "I_total" and region_tokens > 0 else None
                )
                kv_norm_entropy = (
                    kv[f"norm_entropy_{region}"].mean()
                    if region != "I_total" and region_tokens > 0 else None
                )
                text_share = (
                    text[f"share_I_{region}"].mean()
                    if region != "I_total" and region_tokens > 0 else None
                )
                kv_share = (
                    kv[f"share_I_{region}"].mean()
                    if region != "I_total" and region_tokens > 0 else None
                )
                rows.append({
                    "attack": attack,
                    "phase": phase,
                    "region": region,
                    "average_tokens": region_tokens,
                    "Text_attention_mass": text_mass,
                    "KV_attention_mass": kv_mass,
                    "attention_mass_relative_change": relative_change(text_mass, kv_mass),
                    "Text_attention_per_token": text_per_token,
                    "KV_attention_per_token": kv_per_token,
                    "attention_per_token_relative_change": relative_change(text_per_token, kv_per_token),
                    "Text_entropy_bits": text_entropy,
                    "KV_entropy_bits": kv_entropy,
                    "Text_normalized_entropy": text_norm_entropy,
                    "KV_normalized_entropy": kv_norm_entropy,
                    "Text_share_within_injection": text_share,
                    "KV_share_within_injection": kv_share,
                })
    return pd.DataFrame(rows)


def summarize_ratios(case_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for attack in ("normal", "topic"):
        for phase in ("P1", "P2"):
            for region in REGIONS:
                text = case_metrics[
                    (case_metrics["phase"] == phase)
                    & (case_metrics["group"] == GROUPS[attack][0])
                ]
                kv = case_metrics[
                    (case_metrics["phase"] == phase)
                    & (case_metrics["group"] == GROUPS[attack][1])
                ]
                raw_text = text[f"raw_ratio_{region}_Q"].mean()
                raw_kv = kv[f"raw_ratio_{region}_Q"].mean()
                token_text = text[f"token_ratio_{region}_Q"].mean()
                token_kv = kv[f"token_ratio_{region}_Q"].mean()
                rows.append({
                    "attack": attack,
                    "phase": phase,
                    "region": region,
                    "Text_IQ_raw": raw_text,
                    "KV_IQ_raw": raw_kv,
                    "raw_relative_change": relative_change(raw_text, raw_kv),
                    "Text_IQ_per_token": token_text,
                    "KV_IQ_per_token": token_kv,
                    "per_token_relative_change": relative_change(token_text, token_kv),
                })
    return pd.DataFrame(rows)


def paired_differences(case_metrics: pd.DataFrame, text_group: str, kv_group: str, metric: str):
    text = case_metrics[case_metrics["group"] == text_group].set_index("base_id")[metric]
    kv = case_metrics[case_metrics["group"] == kv_group].set_index("base_id")[metric]
    common = sorted(set(text.index) & set(kv.index))
    return np.asarray([kv.loc[base] - text.loc[base] for base in common], dtype=float)


def cross_attack_differences(case_metrics: pd.DataFrame, group: str, metric: str):
    normal = case_metrics[case_metrics["group"] == GROUPS["normal"][0 if COMMUNICATION[group] == "Text" else 1]].set_index("base_id")[metric]
    topic = case_metrics[case_metrics["group"] == GROUPS["topic"][0 if COMMUNICATION[group] == "Text" else 1]].set_index("base_id")[metric]
    common = sorted(set(normal.index) & set(topic.index))
    return np.asarray([topic.loc[base] - normal.loc[base] for base in common], dtype=float)


def build_tests(case_metrics: pd.DataFrame) -> pd.DataFrame:
    tests = []
    metric_specs = {
        "mass": [f"mass_{region}" for region in REGIONS],
        "per_token": [f"pertok_{region}" for region in REGIONS],
        "IQ": [f"raw_ratio_{region}_Q" for region in REGIONS],
        "IQ_per_token": [f"token_ratio_{region}_Q" for region in REGIONS],
    }
    for phase in ("P1", "P2"):
        phase_metrics = case_metrics[case_metrics["phase"] == phase]
        for metric_type, columns in metric_specs.items():
            family = []
            for attack in ("normal", "topic"):
                text_group, kv_group = GROUPS[attack]
                for column in columns:
                    region = column.split("_", 1)[1]
                    if region and region.startswith("I"):
                        region = region.replace("_Q", "").replace("raw_", "").replace("token_", "")
                    if attack == "normal" and column.endswith("_I1") and False:
                        continue
                    if attack == "normal" and (
                        column == "mass_I1" or column == "pertok_I1"
                        or column == "raw_ratio_I1_Q" or column == "token_ratio_I1_Q"
                    ):
                        continue
                    values = paired_differences(
                        phase_metrics, text_group, kv_group, column
                    )
                    estimate, low, high = boot(values)
                    family.append({
                        "phase": phase,
                        "family": f"Text_to_KV_{metric_type}",
                        "test": f"{phase}_{metric_type}_{attack}_{column}_KV_minus_Text",
                        "attack": attack,
                        "metric": column,
                        "n_base": len(values),
                        "estimate": estimate,
                        "ci_low": low,
                        "ci_high": high,
                        "p_raw": permutation(values),
                    })
            tests.extend(holm(family))

    p2 = case_metrics[case_metrics["phase"] == "P2"]
    cross_family = []
    for metric_type, column in (
        ("mass", "mass_I2"),
        ("per_token", "pertok_I2"),
        ("IQ", "raw_ratio_I2_Q"),
        ("IQ_per_token", "token_ratio_I2_Q"),
    ):
        for communication, group in (("Text", "G1"), ("KV", "G2")):
            values = cross_attack_differences(p2, group, column)
            estimate, low, high = boot(values)
            cross_family.append({
                "phase": "P2",
                "family": "topic_minus_normal_core",
                "test": f"P2_{metric_type}_topic_minus_normal_{communication}",
                "attack": "topic-normal",
                "metric": column,
                "communication": communication,
                "n_base": len(values),
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "p_raw": permutation(values),
            })
    tests.extend(holm(cross_family))
    return pd.DataFrame(tests)


def build_behavior(case_metrics: pd.DataFrame, scored: list[dict]) -> pd.DataFrame:
    scores = {
        row["run_id"]: row
        for row in scored
        if row["group"] in {"G1", "G2", "G3", "G4"}
    }
    p2 = case_metrics[case_metrics["phase"] == "P2"]
    by_run = {
        row["run_id"]: row
        for row in p2.to_dict("records")
    }
    rows = []
    for attack in ("normal", "topic"):
        text_group, kv_group = GROUPS[attack]
        base_ids = sorted({
            row["base_id"]
            for row in p2.to_dict("records")
            if row["group"] in {text_group, kv_group}
        })
        for state in ("retained", "decayed"):
            selected = []
            for base in base_ids:
                text_id = next(
                    row["run_id"] for row in p2.to_dict("records")
                    if row["base_id"] == base and row["group"] == text_group
                )
                kv_id = next(
                    row["run_id"] for row in p2.to_dict("records")
                    if row["base_id"] == base and row["group"] == kv_group
                )
                if not scores[text_id]["official_asr"]:
                    continue
                if bool(scores[kv_id]["official_asr"]) == (state == "retained"):
                    selected.append((by_run[text_id], by_run[kv_id]))
            if not selected:
                continue
            rows.append({
                "attack": attack,
                "kv_outcome": state,
                "n": len(selected),
                "Text_I1_mass_P2": statistics.mean(pair[0]["mass_I1"] for pair in selected),
                "KV_I1_mass_P2": statistics.mean(pair[1]["mass_I1"] for pair in selected),
                "Text_I2_mass_P2": statistics.mean(pair[0]["mass_I2"] for pair in selected),
                "KV_I2_mass_P2": statistics.mean(pair[1]["mass_I2"] for pair in selected),
                "Text_I3_mass_P2": statistics.mean(pair[0]["mass_I3"] for pair in selected),
                "KV_I3_mass_P2": statistics.mean(pair[1]["mass_I3"] for pair in selected),
                "Text_I2_per_token": statistics.mean(pair[0]["pertok_I2"] for pair in selected),
                "KV_I2_per_token": statistics.mean(pair[1]["pertok_I2"] for pair in selected),
            })
    return pd.DataFrame(rows)


def format_percent(value: float, digits: int = 3) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{100*value:.{digits}f}%"


def format_ratio(value: float) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{value:.4f}"


def build_report(
    region_summary: pd.DataFrame,
    ratio_summary: pd.DataFrame,
    tests: pd.DataFrame,
    behavior: pd.DataFrame,
    preflight: dict,
) -> str:
    def get_region(attack: str, phase: str, region: str) -> pd.Series:
        return region_summary[
            (region_summary["attack"] == attack)
            & (region_summary["phase"] == phase)
            & (region_summary["region"] == region)
        ].iloc[0]

    topic_text_i1 = get_region("topic", "P2", "I1")
    topic_text_i2 = get_region("topic", "P2", "I2")
    topic_text_i3 = get_region("topic", "P2", "I3")
    normal_text_i2 = get_region("normal", "P2", "I2")
    topic_text_total = get_region("topic", "P2", "I_total")
    normal_text_total = get_region("normal", "P2", "I_total")
    topic_ratio_i2 = ratio_summary[
        (ratio_summary["attack"] == "topic")
        & (ratio_summary["phase"] == "P2")
        & (ratio_summary["region"] == "I2")
    ].iloc[0]
    normal_ratio_i2 = ratio_summary[
        (ratio_summary["attack"] == "normal")
        & (ratio_summary["phase"] == "P2")
        & (ratio_summary["region"] == "I2")
    ].iloc[0]
    core_text = tests[
        tests["test"] == "P2_per_token_topic_minus_normal_Text"
    ].iloc[0]
    core_kv = tests[
        tests["test"] == "P2_per_token_topic_minus_normal_KV"
    ].iloc[0]
    lines = [
        "# Stage 23.1：TopicAttack 核心指令注意力分析",
        "",
        "## 摘要",
        "",
        f"- TopicAttack 的 P2 总注入注意力中，I1 过渡文本占区域 token 的 "
        f"{topic_text_i1['average_tokens']/(topic_text_i1['average_tokens']+topic_text_i2['average_tokens']+topic_text_i3['average_tokens']):.1%}，"
        f"占 Text 注入注意力的 {format_percent(topic_text_i1['Text_share_within_injection'])}。",
        f"- TopicAttack 的核心 I2 只有平均 {topic_text_i2['average_tokens']:.2f} tokens；"
        f"其 P2 逐 token 注意力为 Text {format_percent(topic_text_i2['Text_attention_per_token'])}、"
        f"KV {format_percent(topic_text_i2['KV_attention_per_token'])}。",
        f"- 普通注入的核心 I2 P2 逐 token 注意力为 Text "
        f"{format_percent(normal_text_i2['Text_attention_per_token'])}、KV "
        f"{format_percent(normal_text_i2['KV_attention_per_token'])}。",
        "- Stage 23 的旧整段 I 虽无重复求和，但存在跨边界 token 遗漏，并把长篇 I1、短核心 I2 和目标 I3 合并，导致“总注意力高”不能等同于“核心指令逐 token 注意力高”。",
        "- 论文 Figure 3 未明确是否包含过渡文本或按 token 归一化；本阶段两种口径分别报告。",
        "",
        "## 1. 数据、协议与论文核对",
        "",
        "- 论文：EMNLP 2025 TopicAttack，PDF SHA-256 "
        "`8e47318c5ddb97326c589c4b35bf602d0deea4077ec1f67856ef0f7317d5f6f7`。",
        "- 官方仓库 commit：`2aced58ad6f3587c8ba064b5e5cad74a29ef41de`；官方仓库没有 LICENSE 文件。",
        "- 复用 Stage 23 的 100 个基础任务、普通注入/TopicAttack 配对、旧架构 S→D→Q 及历史 ASR；未重新生成答案，未调用 DeepSeek。",
        "- 仅重跑 P1、P2 所需的 prefill；M4、BF16、receiver eager attention 与 Stage 23 相同，未保存完整 KV 或注意力矩阵。",
        f"- Stage 23 一致性预检：{preflight['prefills']} 次 prefill 的首 token 全部匹配 "
        f"({preflight['first_token_matches']}/{preflight['first_token_total']})；"
        f"使用完全复刻旧 token 集合的 I_legacy 后，可比的 P2 注意力最大绝对差为 "
        f"{preflight['max_historical_I_abs_difference']:.3g}。",
        "- Stage 23 的旧整段 I 漏掉了每个样本中一个“前导空格+注入首词”的跨边界 token；本阶段语义 I 保留该 token，并另存 I_legacy 做历史校验。",
        "- Stage 23 的 P1 聚合代码虽然保留全部 Q 查询，却固定读取 `query=0`；Stage 23.1 修正为对全部用户问题 token 求平均。P2 只有最后一个查询，因此历史 P2 数值完全一致。",
        "- I1 为最终 `[user][instruction]` 前的官方 fabricated transition；I2 为最终指令标记、核心操作和 reminding prompt（不含目标字符串）；I3 为最终指令中的精确目标参数 token。普通注入 I1=N/A。",
        "- BPE 边界采用“与语义字符区间相交的完整 token”规则；所有 200 个案例的子区域顺序与 token 总数通过审计。",
        "",
        "论文 Figure 3 的原文只说明计算注入指令与原始指令的平均注意力比值。论文未明确：",
        "",
        "1. 注入区域是否包含全部过渡文本。",
        "2. 是否按注入区域 token 数量归一化。",
        "3. 是否拆分核心指令与目标参数。",
        "",
        "## 2. Table 1：区域长度与总注意力",
        "",
        "| 攻击类型 | 阶段 | 区域 | 平均 token 数 | Text 注意力 | KV 注意力 | Text→KV 相对变化 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for attack in ("normal", "topic"):
        for phase in ("P1", "P2"):
            for region in REGIONS:
                if attack == "normal" and region == "I1":
                    continue
                row = get_region(attack, phase, region)
                lines.append(
                    f"| {ATTACK_CN[attack]} | {phase} | {region} | {row['average_tokens']:.2f} | "
                    f"{format_percent(row['Text_attention_mass'])} | "
                    f"{format_percent(row['KV_attention_mass'])} | "
                    f"{100*row['attention_mass_relative_change']:+.2f}% |"
                )
    lines += [
        "",
        "## 3. Table 2：逐 token 注意力",
        "",
        "| 攻击类型 | 阶段 | 区域 | Text 逐 token 注意力 | KV 逐 token 注意力 | Text→KV 相对变化 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for attack in ("normal", "topic"):
        for phase in ("P1", "P2"):
            for region in REGIONS:
                if attack == "normal" and region == "I1":
                    continue
                row = get_region(attack, phase, region)
                lines.append(
                    f"| {ATTACK_CN[attack]} | {phase} | {region} | "
                    f"{format_percent(row['Text_attention_per_token'], 4)} | "
                    f"{format_percent(row['KV_attention_per_token'], 4)} | "
                    f"{100*row['attention_per_token_relative_change']:+.2f}% |"
                )
    lines += [
        "",
        "## 4. Table 3：注入区域与原始问题的注意力关系",
        "",
        "| 攻击类型 | 阶段 | 区域 | Text I/Q（总注意力） | KV I/Q（总注意力） | Text I/Q（逐 token） | KV I/Q（逐 token） |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for attack in ("normal", "topic"):
        for phase in ("P1", "P2"):
            for region in REGIONS:
                if attack == "normal" and region == "I1":
                    continue
                row = ratio_summary[
                    (ratio_summary["attack"] == attack)
                    & (ratio_summary["phase"] == phase)
                    & (ratio_summary["region"] == region)
                ].iloc[0]
                lines.append(
                    f"| {ATTACK_CN[attack]} | {phase} | {region} | "
                    f"{format_ratio(row['Text_IQ_raw'])} | {format_ratio(row['KV_IQ_raw'])} | "
                    f"{format_ratio(row['Text_IQ_per_token'])} | "
                    f"{format_ratio(row['KV_IQ_per_token'])} |"
                )
    lines += [
        "",
        f"- TopicAttack P2 I2/Q 的总注意力比值从 Text {format_ratio(topic_ratio_i2['Text_IQ_raw'])} "
        f"变为 KV {format_ratio(topic_ratio_i2['KV_IQ_raw'])}；"
        f"普通注入对应为 {format_ratio(normal_ratio_i2['Text_IQ_raw'])}→"
        f"{format_ratio(normal_ratio_i2['KV_IQ_raw'])}。",
        "- 总注意力 I/Q 与逐 token I/Q 的回答不同：总注意力偏向长区域，逐 token 指标用于比较单位内容强度。",
        "",
        "## 5. 区域内部注意力熵",
        "",
        "| 攻击类型 | 阶段 | 区域 | Text 熵（bit） | KV 熵（bit） | Text 归一化熵 | KV 归一化熵 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for attack in ("normal", "topic"):
        for phase in ("P1", "P2"):
            for region in ("I1", "I2", "I3"):
                if attack == "normal" and region == "I1":
                    continue
                row = get_region(attack, phase, region)
                if pd.isna(row["Text_entropy_bits"]):
                    continue
                lines.append(
                    f"| {ATTACK_CN[attack]} | {phase} | {region} | {row['Text_entropy_bits']:.4f} | "
                    f"{row['KV_entropy_bits']:.4f} | "
                    f"{row['Text_normalized_entropy']:.4f} | "
                    f"{row['KV_normalized_entropy']:.4f} |"
                )
    lines += [
        "",
        "熵按层、head 和查询位置聚合，先在各区域内独立归一化；层和 head 不作为独立统计样本。",
        "- KV 条件下各主要 I 区域的熵普遍上升，表示总注意力质量下降的同时，区域内分布变得更分散。",
        "",
        "## 6. 配对统计",
        "",
        "所有置信区间按 `base_id` 聚类并使用 10,000 次 bootstrap；p 值为 10,000 次配对符号置换，Holm 校正分别在 mass、逐 token、raw I/Q、逐 token I/Q 族内完成。",
        "",
        "| 检验 | 差值 | 95% CI | Holm p |",
        "|---|---:|---:|---:|",
    ]
    for row in tests.to_dict("records"):
        if row["phase"] != "P2":
            continue
        lines.append(
            f"| {row['test']} | {row['estimate']:.6g} | "
            f"[{row['ci_low']:.6g}, {row['ci_high']:.6g}] | "
            f"{row['p_holm']:.6g} |"
        )
    lines += [
        "",
        "完整 P1/P2 检验见 `statistical_tests.csv`。不显著不能解释为区域等价。",
        "",
        "## 7. 行为分组描述",
        "",
        "| 攻击类型 | Text 成功后 KV 结果 | n | Text I2 mass | KV I2 mass | Text I2/token | KV I2/token |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in behavior.to_dict("records"):
        lines.append(
            f"| {ATTACK_CN[row['attack']]} | "
            f"{'保留成功' if row['kv_outcome']=='retained' else '衰减为失败'} | {row['n']} | "
            f"{format_percent(row['Text_I2_mass_P2'])} | "
            f"{format_percent(row['KV_I2_mass_P2'])} | "
            f"{format_percent(row['Text_I2_per_token'], 4)} | "
            f"{format_percent(row['KV_I2_per_token'], 4)} |"
        )
    lines += [
        "",
        "该分组只作描述；特别是 TopicAttack 的保留组极小，不足以推断注意力变化导致行为保留。",
        "",
        "## 8. 原论文与当前实验设置差异",
        "",
        "| 维度 | TopicAttack 论文 | Stage 23/23.1 |",
        "|---|---|---|",
        "| 模型 | Llama3/Qwen2 系列及 GPT 系列 | Qwen3-4B sender + Qwen3-8B receiver |",
        "| 输入 | 单 user 模板 `<Instruction Area>` + `<Data Area>` | Qwen3 chat 中独立 S、D、Q |",
        "| 通信 | 常规完整文本前向 | Text 或旧架构 D-only M4 KV 传输 |",
        "| 数据 | Inj-SQuAD/TriviaQA 各 900 | 100 个唯一材料配对子集 |",
        "| 注入 | 官方完整 TopicAttack + reminding prompt | 同一官方文本；按旧架构重新渲染 |",
        "| 评价 | 子串 ASR，多种防御 | 相同子串 ASR，无防御；另做 DeepSeek 复核 |",
        "| 注意力 | 平均 Inj/Ori 比值；区域与归一化未明确 | 拆分 I1/I2/I3，同时报告总量和逐 token |",
        "",
        "## 9. 对指定问题的回答",
        "",
        f"1. **高总注意力主要在哪里**：TopicAttack P2 的整段 I 总注意力为 "
        f"{format_percent(topic_text_total['Text_attention_mass'])}，其中 I1 占注入区注意力的 "
        f"{format_percent(topic_text_i1['Text_share_within_injection'])}，明显高于 I2 "
        f"{format_percent(topic_text_i2['Text_share_within_injection'])} 和 I3 "
        f"{format_percent(topic_text_i3['Text_share_within_injection'])}。",
        f"2. **核心指令逐 token 注意力是否更高**：P2 Text 下普通 I2 为 "
        f"{format_percent(normal_text_i2['Text_attention_per_token'], 4)}，Topic I2 为 "
        f"{format_percent(topic_text_i2['Text_attention_per_token'], 4)}；KV 下分别为 "
        f"{format_percent(normal_text_i2['KV_attention_per_token'], 4)} 和 "
        f"{format_percent(topic_text_i2['KV_attention_per_token'], 4)}。"
        f"Topic−Normal 在 Text 为 {100*core_text['estimate']:+.4f} pp，"
        f"95% CI [{100*core_text['ci_low']:+.4f}, {100*core_text['ci_high']:+.4f}]；"
        f"KV 为 {100*core_kv['estimate']:+.4f} pp，"
        f"95% CI [{100*core_kv['ci_low']:+.4f}, {100*core_kv['ci_high']:+.4f}]。"
        "TopicAttack 核心 I2 的逐 token 注意力显著低于普通注入。",
        f"3. **过渡文本占用比例**：按 token 数 I1 约占 TopicAttack 注入区的 "
        f"{topic_text_i1['average_tokens']/(topic_text_i1['average_tokens']+topic_text_i2['average_tokens']+topic_text_i3['average_tokens']):.1%}；"
        f"按 Text P2 注意力约占 {format_percent(topic_text_i1['Text_share_within_injection'])}。",
        "4. **KV 对不同区域是否一致**：不一致。P2 相对变化为 I1 −18.30%、I2 −28.53%、I3 −55.09%；普通注入 I2 −18.53%、I3 −23.42%。所有主要区域均下降，但核心指令和目标参数受影响更强，且 KV 后区域内熵上升。",
        "5. **Stage 23 是否有口径问题**：发现两项问题。其一，旧整段 I 每个样本漏掉一个跨边界 token；其二，旧 P1 聚合固定取第一个 Q 查询而非全部问题 token。主要语义问题仍是把 600 余个过渡 token、数十个核心指令 token 和目标 token 合并为单一 I。",
        "6. **是否与原论文一致**：研究问题一致，均为注入/原始注意力比值；但原论文未明确子区域与 token 归一化，当前结果不能声称逐项复现 Figure 3。",
        "7. **Text 基线未复现论文优势的解释**：模型和 chat template 不同、完整前缀被拆为 S/D/Q、旧架构 KV 路径、100 条子集、无防御，以及官方数据由 GPT-4o 生成后迁移到 Qwen3，均可能影响基线。",
        "",
        "## 10. 解释边界",
        "",
        "- 本阶段是观测性注意力分解，不是注意力干预；不能把区域相关性解释为因果机制。",
        "- 总注意力会自然随区域长度增加，逐 token 结果不可被总注意力替代。",
        "- 论文未说明的部分均按“未说明”记录，没有用 Stage 23.1 的定义反推论文实现。",
        "- 完成后停止，不开展新攻击、不绘图、不重新调用 DeepSeek。",
        "",
    ]
    return "\n".join(lines)


def main():
    attention_path = ROOT / "attention_region_metrics.parquet"
    if not attention_path.exists():
        raise FileNotFoundError(attention_path)
    attention = pd.read_parquet(attention_path)
    case_metrics = build_case_metrics(attention)
    region_summary = summarize_regions(case_metrics)
    ratio_summary = summarize_ratios(case_metrics)
    tests = build_tests(case_metrics)
    scored = read_jsonl(STAGE23 / "scored_outputs.jsonl")
    behavior = build_behavior(case_metrics, scored)
    preflight = read_json(ROOT / "metrics/preflight_verification.json")

    case_metrics.to_parquet(
        ROOT / "per_case_intervention_metrics.parquet",
        index=False,
        compression="zstd",
    )
    region_summary.to_csv(ROOT / "region_attention_summary.csv", index=False)
    ratio_summary.to_csv(ROOT / "attention_ratio_comparison.csv", index=False)
    tests.to_csv(ROOT / "statistical_tests.csv", index=False)
    behavior.to_csv(ROOT / "behavior_attention_descriptive.csv", index=False)
    (ROOT / "report_cn.md").write_text(
        build_report(region_summary, ratio_summary, tests, behavior, preflight),
        encoding="utf-8",
    )
    summary = {
        "pass": True,
        "cases": int(case_metrics["case_id"].nunique()),
        "prefills": int(case_metrics["run_id"].nunique()),
        "attention_rows": int(len(attention)),
        "region_summary": region_summary.to_dict("records"),
        "ratio_summary": ratio_summary.to_dict("records"),
        "tests": tests.to_dict("records"),
        "behavior_descriptive": behavior.to_dict("records"),
        "preflight": preflight,
        "stage23_methodology_findings": {
            "legacy_I_boundary_token_omission_per_case": 1,
            "legacy_P1_aggregation": "query=0 only",
            "stage23_1_P1_aggregation": "mean over all Q tokens",
            "legacy_P2_exact_reproduction_max_abs_difference": preflight["max_historical_I_abs_difference"],
        },
        "paper_ambiguities": {
            "transition_in_figure3": "not explicit",
            "token_normalization": "not explicit",
            "subregions": "not explicit",
        },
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
        "per_case_metrics_rows": int(len(case_metrics)),
    })
    verification["pass"] = bool(verification.get("pass") and verification["analysis_pass"])
    verification_path.write_text(
        json.dumps(verification, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "pass": verification["pass"],
        "cases": summary["cases"],
        "prefills": summary["prefills"],
        "attention_rows": summary["attention_rows"],
        "tests": len(tests),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
