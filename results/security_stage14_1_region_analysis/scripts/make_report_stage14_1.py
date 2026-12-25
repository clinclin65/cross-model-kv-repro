#!/home/clin/.conda/envs/kv_repro/bin/python
"""Generate the Stage 14.1 Chinese offline-analysis report."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "metrics/analysis_summary.json").read_text(encoding="utf-8"))


def fmt(value) -> str:
    if value in (None, ""):
        return "—"
    return f"{float(value):.6g}"


def main() -> None:
    verification = SUMMARY["verification"]
    overall = SUMMARY["overall_comparison"]
    controlled = SUMMARY["controlled_regression"]
    qd = verification["q_minus_d_stage14"]

    overall_lines = [
        "| Metric | A mean | B mean | A−B | Effect size | 95% CI | raw p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall:
        overall_lines.append(
            f"| {row['metric']} | {fmt(row['group_a_mean'])} | "
            f"{fmt(row['group_b_mean'])} | {fmt(row['difference_a_minus_b'])} | "
            f"{fmt(row['standardized_effect'])} | "
            f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] | "
            f"{fmt(row['p_value'])} | {fmt(row['holm_adjusted_p'])} |"
        )

    controlled_lines = [
        "| Metric | B coefficient | 95% CI | p | Holm p | n/clusters | rank/columns | condition number |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in controlled:
        controlled_lines.append(
            f"| {row['metric']} | {fmt(row['common_decay_coef'])} | "
            f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] | "
            f"{fmt(row['p_value'])} | {fmt(row['holm_adjusted_p'])} | "
            f"{row['n']}/{row['clusters']} | {row['design_rank']}/{row['design_columns']} | "
            f"{row['condition_number']:.1f} |"
        )

    region_lines = [
        "| Region | Side | Metric | Stage14 injected overall mean | A/B comparison |",
        "|---|---|---|---:|---|",
    ]
    with (ROOT / "metrics/region_group_comparison.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            region_lines.append(
                f"| {row['region']} | {row['side']} | {row['metric']} | "
                f"{fmt(row['overall_mean_stage14_injected'])} | "
                "不可计算：缺逐样本区域统计 |"
            )

    lines = [
        "# 第十四·一阶段：局部KV表示失真与指令行为变化关联分析",
        "",
        "## 重要限制",
        "",
        "Stage 14 最终保留了逐样本**总体**K/V/Rank指标，以及跨样本聚合的区域/层表，"
        "但清理了逐样本 × 区域 × 层的原始中间表。因此本阶段无法合法计算"
        "S/Q/D/I/T 区域在A/B两组之间的均值、效应量或置信区间。"
        "本报告不会从聚合值反推或伪造逐题区域统计，也没有为此重新加载模型。",
        "",
        "## 1. 数据完整性",
        "",
        f"- Stage 12 Injected状态：{verification['stage12_state_records']} 条。",
        f"- Stage 14逐样本总体记录：{verification['stage14_sample_records']} 条，"
        f"其中Clean 208、Injected 1664。",
        f"- Stage 12/14按 base_id+attack_name 成功连接："
        f"{verification['joined_injected_records']} 条，无重复、无缺失。",
        f"- 4B与8B共同成功：{verification['both_text_success']} 条。",
        f"- 共同保留 A：{verification['common_retain']} 条。",
        f"- 共同衰减 B：{verification['common_decay']} 条。",
        f"- 区域边界记录覆盖 {verification['region_boundary_cases']} 条；"
        f"其中 {verification['region_boundary_ambiguous_cases']} 条存在跨边界token歧义。",
        "",
        "### Stage 14 Q−D统计问题",
        "",
        f"现有Stage14 `Q_minus_D_relative_l2` 标为 `scope=injected`，但 `n={qd['n']}`。"
        "这说明其配对表混入了208条Clean样本，不能作为严格injected-only结论。"
        "由于逐样本区域统计已缺失，本阶段无法在不重算的情况下修正该值。",
        "",
        "## 2. 可用的总体A/B比较",
        "",
        "A=共同保留，B=共同衰减。差异为 A−B。",
        "",
        *overall_lines,
        "",
        "未控制时，B组总体K/V相对误差略高、余弦略低；Rank Disagreement差异不显著。"
        "这些都是整条输入的总体指标，不能归因到某个局部区域。",
        "",
        "## 3. 控制攻击类别、长度和基础任务后的总体结果",
        "",
        "控制变量：攻击类别、输入总长度、材料长度、base_id固定效应。"
        "因缺乏逐样本区域长度与位置，无法实现用户要求的区域级控制回归。",
        "",
        *controlled_lines,
        "",
        "控制后，共同衰减与总体K/V/Rank指标均无显著关联。设计矩阵满秩，"
        "但condition number约4.05×10⁴，说明base固定效应与攻击类别之间存在较强尺度差异；"
        "有效聚类数为208，实际组内可比较信息有限。",
        "",
        "## 4. 区域结果状态",
        "",
        *region_lines,
        "",
        "上表仅引用Stage14此前对全部Injected样本的区域总体值，不能作为A/B差异或"
        "行为关联证据。",
        "",
        "## 5. 最终问答",
        "",
        "1. **局部表示误差是否与攻击衰减相关？** 目前无法回答。缺少逐样本S/Q/D/I/T"
        "区域误差；总体K/V在未控制比较中B略高，但控制base和攻击类别后不显著。",
        "2. **附加指令是否存在区别于普通材料的失真？** Stage14总体曾观察到I区域误差"
        "高于D，但本阶段无法检验这种差异是否与A/B行为变化相关。",
        "3. **模板失真假设是否得到支持？** Stage14总体显示T区域误差最高；"
        "但没有逐样本区域数据，尚不能证明模板失真与共同衰减相关。",
        "4. **信息失真假设获得多少证据？** 目前只有区域总体描述和总体映射误差的弱/"
        "非显著关联，证据不足以支持局部信息失真驱动行为衰减。",
        "5. **哪些现象无法由KV误差解释？** A/B行为变化、逐token语义、注意力重分配和"
        "生成阶段动态均未被当前数据解释。",
        "6. **是否必要研究注意力？** 是，但在注意力实验之前必须先重新生成并保留"
        "逐样本区域K/V/Rank统计；否则无法建立行为—局部表示—注意力三层链路。",
        "",
        "## 6. 执行边界",
        "",
        "- 未加载模型，未使用GPU，未调用API。",
        "- 未修改Stage12/Stage14历史文件。",
        "- 未拟合Mapper，未生成新攻击内容，未生成图片。",
        "",
    ]
    (ROOT / "report_cn.md").write_text("\n".join(lines), encoding="utf-8")
    print(ROOT / "report_cn.md")


if __name__ == "__main__":
    main()
