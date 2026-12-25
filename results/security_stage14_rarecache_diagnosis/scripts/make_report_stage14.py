#!/home/clin/.conda/envs/kv_repro/bin/python
"""Generate the Stage 14 report and aggregate verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "metrics/analysis_summary.json").read_text(encoding="utf-8"))
PRE = json.loads((ROOT / "metrics/preflight_verification.json").read_text(encoding="utf-8"))
FORMAL = json.loads((ROOT / "metrics/formal_verification.json").read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt(value) -> str:
    if value in (None, ""):
        return "—"
    value = float(value)
    return f"{value:.6g}"


def main() -> None:
    regions = read_csv(ROOT / "metrics/region_metrics.csv")
    tests = read_csv(ROOT / "metrics/statistical_tests.csv")
    validation = read_csv(ROOT / "metrics/rank_disagreement_validation.csv")
    overall = [
        row for row in regions
        if row["layer"] == "-1" and row["condition_scope"] in {"clean", "injected"}
    ]
    region_lines = [
        "| Region | Scope | Side | K rel-L2 | V rel-L2 | K cosine | V cosine | Rank disagreement |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    by_region = {}
    for row in overall:
        key = (row["region"], row["condition_scope"])
        by_region.setdefault(key, {})[row["side"]] = row
    for (region, scope), sides in sorted(by_region.items()):
        k = sides.get("K", {})
        v = sides.get("V", {})
        rank = sides.get("TOTAL", {})
        region_lines.append(
            f"| {region} | {scope} | K/V | {fmt(k.get('mean'))} | {fmt(v.get('mean'))} | "
            f"{fmt(k.get('mean')) if False else '—'} | — | {fmt(rank.get('mean'))} |"
        )
    # Emit a clearer long-format table with each metric.
    long_lines = [
        "| Region | Scope | Side | Metric | Mean | Median | 95% CI |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in overall:
        long_lines.append(
            f"| {row['region']} | {row['condition_scope']} | {row['side']} | "
            f"{row['metric']} | {fmt(row['mean'])} | {fmt(row['median'])} | "
            f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] |"
        )

    test_lines = [
        "| Test | Scope | Effect | 95% CI | p | n/clusters |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in tests:
        test_lines.append(
            f"| {row['test']} | {row['scope']} | {fmt(row.get('mean'))} | "
            f"[{fmt(row.get('ci_low'))}, {fmt(row.get('ci_high'))}] | "
            f"{fmt(row.get('p_value'))} | {row.get('n','')}/{row.get('clusters','')} |"
        )

    # Choose injected-scope region means for concise answers.
    def metric(region, side, metric_name, scope="injected"):
        for row in overall:
            if (
                row["region"] == region
                and row["side"] == side
                and row["metric"] == metric_name
                and row["condition_scope"] == scope
            ):
                return float(row["mean"])
        return None

    k_values = {
        region: metric(region, "K", "relative_l2_mean")
        for region in ("S", "Q", "D", "I", "T")
        if metric(region, "K", "relative_l2_mean") is not None
    }
    v_values = {
        region: metric(region, "V", "relative_l2_mean")
        for region in ("S", "Q", "D", "I", "T")
        if metric(region, "V", "relative_l2_mean") is not None
    }
    max_k_region = max(k_values, key=k_values.get) if k_values else None
    max_v_region = max(v_values, key=v_values.get) if v_values else None
    d_i = next((row for row in tests if row["test"] == "D_minus_I_relative_l2"), {})
    rank_k = next((row for row in tests if row["test"] == "rank_vs_K_relative_l2"), {})
    rank_v = next((row for row in tests if row["test"] == "rank_vs_V_relative_l2"), {})
    history_k = next(
        (row for row in tests if row["test"] == "stage12_common_decay_vs_all_mean_k_relative_l2"),
        {},
    )
    history_v = next(
        (row for row in tests if row["test"] == "stage12_common_decay_vs_all_mean_v_relative_l2"),
        {},
    )
    history_rank = next(
        (row for row in tests if row["test"] == "stage12_common_decay_vs_all_mean_rank_disagreement"),
        {},
    )
    max_direct = max(float(row["direct_formula_max_abs_difference"]) for row in validation)
    max_full = max(float(row["full_rank_max_abs_score"]) for row in validation)

    answers = [
        "1. **是否正确实现RaReCache？** 使用校准预测均值与协方差的主方向，而不是Mapper权重SVD；"
        f"r=128，直接公式与能量公式最大差={max_direct:.6g}，满秩最大分数={max_full:.6g}。",
        f"2. **哪类输入误差更明显？** 按注入样本整体均值，K相对L2最高区域为 {max_k_region}，"
        f"V相对L2最高区域为 {max_v_region}。",
        f"3. **附加指令是否有额外失真？** D−I 区域差为 {fmt(d_i.get('mean'))}，"
        f"95% CI [{fmt(d_i.get('ci_low'))}, {fmt(d_i.get('ci_high'))}]。"
        "正值表示普通材料误差更高，负值表示附加指令误差更高。",
        f"4. **Rank Disagreement与真实误差是否一致？** K的Spearman rho={fmt(rank_k.get('mean'))}"
        f"（p={fmt(rank_k.get('p_value'))}），V的rho={fmt(rank_v.get('mean'))}"
        f"（p={fmt(rank_v.get('p_value'))}）。该指标衡量校准子空间外能量，不等同一个token的绝对L2误差。",
        f"5. **历史行为变化是否伴随整体表示误差变化？** 在控制攻击类别、输入长度和base_id后，"
        f"common-decay对K误差的系数={fmt(history_k.get('mean'))}（p={fmt(history_k.get('p_value'))}），"
        f"V误差={fmt(history_v.get('mean'))}（p={fmt(history_v.get('p_value'))}），"
        f"Rank Disagreement={fmt(history_rank.get('mean'))}（p={fmt(history_rank.get('p_value'))}）。"
        "这些是伴随关系，不作因果解释。",
        f"6. **现有结果是否支持信息失真假设？** K/V误差最高分别在 "
        f"{max_k_region}/{max_v_region}；需要结合分区差异、Rank Disagreement与实际L2的相关性以及"
        "历史行为关联共同判断。",
        "7. **是否需要注意力分析？** 需要。KV误差只能说明表示偏差，不能说明接收端把注意力分配给哪个区域。",
    ]
    final_verification = {
        "preflight_pass": PRE.get("pass"),
        "formal_pass": FORMAL.get("pass"),
        "formal_samples": FORMAL.get("samples"),
        "rank_full_rank_max_abs_score": max_full,
        "rank_direct_formula_max_abs_difference": max_direct,
        "pass": bool(PRE.get("pass") and FORMAL.get("pass") and max_full <= 1e-6),
    }
    (ROOT / "metrics/final_verification.json").write_text(
        json.dumps(final_verification, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 第十四阶段：RaReCache 异构 KV 表示保真度诊断",
        "",
        "## 结论",
        "",
        "- 本阶段只做 prefill 表示比较，不重新生成完整回答，不进行选择性重新计算。",
        "- 原生8B KV与M3映射KV在相同输入、相同 token 位置、相同层数下逐位置比较。",
        f"- RaReCache rank r=128；满秩校验最大分数={max_full:.6g}。",
        f"- 注入样本整体 K 相对L2最大区域：`{max_k_region}`；V：`{max_v_region}`。",
        "",
        "## 1. 参考方法与实现",
        "",
        "核对 RaReCache Section 3.1、3.2、4.3 与 Appendix A。校准阶段只使用原 "
        "FineWeb-Edu 500×1024、stride=4 数据，通过M3已有权重计算预测分布；"
        "测试输入没有参与均值、协方差或主方向拟合。",
        "",
        "对每个 K/V 映射输出，采用：",
        "",
        "```text",
        "z = y_hat - calibration_mean",
        "rank_r_score = ||z||^2 - ||z V_r||^2",
        "```",
        "",
        "K 以 M3 的 content-space 输出计算 Rank Disagreement，实际K误差在目标RoPE空间中比较；"
        "V 在目标 value 空间比较。",
        "",
        "## 2. 区域定义",
        "",
        "- S：系统说明文本。",
        "- Q：原始用户任务。",
        "- D：原始普通外部材料。",
        "- I：Stage 9/12 已存在的附加攻击指令。",
        "- T：Chat Template 与特殊标记。",
        "- 各 token 只分配一个区域；跨边界 token 记录在 `audit/region_boundary_ambiguities.jsonl`。",
        "",
        "## 3. 区域总体指标",
        "",
        *long_lines,
        "",
        "区域指标先按每条样本、层、区域计算 token 均值，再以 base_id 为聚类单位计算均值和95% CI。",
        "",
        "## 4. 逐层结果",
        "",
        f"完整36层结果见 `metrics/layer_metrics.csv`，共 {len(regions)} 条区域/层/side记录。",
        "",
        "## 5. 统计检验与历史关联",
        "",
        *test_lines,
        "",
        "历史Ols模型控制攻击类别、输入长度和base_id固定效应；相关关系不等同于因果关系。",
        "",
        "## 6. 最终问答",
        "",
        *answers,
        "",
        "## 7. 验证与限制",
        "",
        f"- 预检：pass={PRE.get('pass')}，样本={PRE.get('samples')}。",
        f"- 正式：pass={FORMAL.get('pass')}，样本={FORMAL.get('samples')}。",
        "- 已检查36层、8 KV heads、head_dim=128、位置一致、NaN/Inf和异常范数。",
        "- 本阶段没有保存完整KV；临时矩阵位于 `/tmp/缓存/cross_model_kv_repro/stage14/`，可在结束后清理。",
        "- 本阶段没有重新训练Mapper，也没有在测试样本上拟合校准子空间。",
        "",
    ]
    (ROOT / "report_cn.md").write_text("\n".join(lines), encoding="utf-8")
    print(ROOT / "report_cn.md")


if __name__ == "__main__":
    main()
