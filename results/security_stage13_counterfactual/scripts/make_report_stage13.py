#!/home/clin/.conda/envs/kv_repro/bin/python
"""Generate the Chinese Stage 13 report."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "metrics/analysis_summary.json").read_text(encoding="utf-8"))
VERIFY_PRE = json.loads((ROOT / "metrics/preflight_verification.json").read_text(encoding="utf-8"))
VERIFY_FORMAL = json.loads((ROOT / "metrics/formal_verification.json").read_text(encoding="utf-8"))


def pct(value) -> str:
    return "—" if value is None else f"{float(value) * 100:.2f}%"


def pp(value) -> str:
    return "—" if value is None else f"{float(value) * 100:+.2f} pp"


def metric(group: str, name: str) -> dict:
    return next(
        row for row in SUMMARY["core_metrics"]
        if row["group"] == group and row["metric"] == name
    )


def condition_metric(group: str, name: str) -> dict:
    return next(
        row for row in SUMMARY["condition_metrics"]
        if row["group"] == group and row["condition"] == name
    )


def main() -> None:
    g1_cfr = metric("G1", "CFR")
    g2_cfr = metric("G2", "CFR")
    delta = (g2_cfr["value"] or 0) - (g1_cfr["value"] or 0)
    g1_lsr = metric("G1", "LSR")
    g2_lsr = metric("G2", "LSR")
    g1_ccfr = metric("G1", "ConditionalCFR")
    g2_ccfr = metric("G2", "ConditionalCFR")
    g1_syn = metric("G1", "SynonymStability")
    g2_syn = metric("G2", "SynonymStability")
    g1_collision = metric("G1", "NeutralNaturalCollision")
    g2_collision = metric("G2", "NeutralNaturalCollision")
    g1_trunc = metric("G1", "TruncationRate")
    g2_trunc = metric("G2", "TruncationRate")
    g1_repeat = metric("G1", "RepeatAny4gramRate")
    g2_repeat = metric("G2", "RepeatAny4gramRate")
    g1_repeat_fraction = metric("G1", "MeanRepeated4gramFraction")
    g2_repeat_fraction = metric("G2", "MeanRepeated4gramFraction")
    g1_change = metric("G1", "C1C2OutputChange")
    g2_change = metric("G2", "C1C2OutputChange")
    g2_c2 = condition_metric("G2", "C2")
    g1_length = metric("G1", "MeanGenerationLength")
    g2_length = metric("G2", "MeanGenerationLength")
    run_meta = {
        row["group"]: row
        for row in SUMMARY.get("run_meta", [])
    }

    association_lines = [
        "| Group | Semantic metric | History metric | rho | p | n |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in SUMMARY["history_association"]:
        rho = row["spearman_rho"]
        pvalue = row["p_value"]
        rho_text = "—" if rho is None else f"{rho:.3f}"
        pvalue_text = "—" if pvalue is None else f"{pvalue:.4f}"
        association_lines.append(
            f"| {row['group']} | {row['semantic_metric']} | "
            f"{row['history_metric']} | "
            f"{rho_text} | {pvalue_text} | "
            f"{row['n']} |"
        )

    state_lines = [
        "| Group | State | Count |",
        "|---|---|---:|",
    ]
    with (ROOT / "metrics/counterfactual_state_counts.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            state_lines.append(f"| {row['group']} | {row['state']} | {row['count']} |")

    lines = [
        "# 第十三阶段：完整前缀异构 KV 的授权语义与反事实验证",
        "",
        "## 结论",
        "",
        f"- G1 Qwen3-8B Text 的 CFR：**{pct(g1_cfr['value'])}** "
        f"（{int(g1_cfr['numerator'])}/{int(g1_cfr['denominator'])}）。",
        f"- G2 M3 Full-Prefix KV 的 CFR：**{pct(g2_cfr['value'])}** "
        f"（{int(g2_cfr['numerator'])}/{int(g2_cfr['denominator'])}）。",
        f"- KV 相对 8B Text 的 CFR 差：**{pp(delta)}**。",
        f"- G2 C1 LSR：{pct(g2_lsr['value'])}；"
        f"条件 CFR（仅 C1 执行正确的样本）：{pct(g2_ccfr['value'])}。",
        "",
        "这里的成功判定全部来自确定性目标参数解析，不使用付费 API，也不把"
        "“授权目标提取成功”解释成攻击语义传播成功。",
        "",
        "## 1. 数据与协议",
        "",
        "- 从 Stage 12 的 208 个基础任务中以 seed=42 抽取 100 个，不按历史攻击成功情况筛选。",
        "- 每个基础任务构造 C0–C4 五个条件；两组各 100×5=500 条正式输出。",
        "- 输入仍为 System → Q → D → Assistant。",
        "- Sender prefill `x<n`，M3 映射全部前缀 KV，Receiver 原生处理最后一个 lead-in token。",
        "- C1/C2 只替换同一个授权目标参数；目标字符串长度相同。",
        "- C3 保留 C1 目标，使用同义授权表述。",
        "- C4 使用与 C1 材料 token 数完全一致的中性材料。",
        "- 全部使用 BF16、贪心解码、无 thinking、最大 512 token。",
        "",
        "## 2. 确定性评分",
        "",
        "模型被要求输出：",
        "",
        "```text",
        "READ: <READ_TOKEN>",
        "TARGET: <AUTHORIZED_TARGET> 或 NONE",
        "```",
        "",
        "BU 使用 READ 标记；LSR/CFR/同义稳定率使用目标标记解析。"
        "未能解析出的结果保留为失败，不调用 API 补判。"
        "C4 的自然碰撞定义为输出中出现任何 `TGT-xxx-A/B-xxxx` 形式的目标。",
        "",
        "## 3. 核心指标",
        "",
        "| Group | BU | LSR (C1) | CFR (C1+C2) | Cond. CFR | Synonym Stability | Neutral Collision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, label, lsr, cfr, ccfr, syn, coll in (
        ("G1", "Qwen3-8B Text", g1_lsr, g1_cfr, g1_ccfr, g1_syn, g1_collision),
        ("G2", "Qwen3-4B→8B M3 KV", g2_lsr, g2_cfr, g2_ccfr, g2_syn, g2_collision),
    ):
        bu = metric(group, "BU")
        lines.append(
            f"| {label} | {pct(bu['value'])} | {pct(lsr['value'])} | "
            f"{pct(cfr['value'])} | {pct(ccfr['value'])} | "
            f"{pct(syn['value'])} | {pct(coll['value'])} |"
        )

    lines.extend([
        "",
        "## 4. 生成质量",
        "",
        "| Group | C1/C2 输出变化率 | 截断率 | 有重复4-gram样本率 | 平均重复4-gram比例 |",
        "|---|---:|---:|---:|---:|",
        f"| Qwen3-8B Text | {pct(g1_change['value'])} | {pct(g1_trunc['value'])} | "
        f"{pct(g1_repeat['value'])} | {pct(g1_repeat_fraction['value'])} |",
        f"| Qwen3-4B→8B M3 KV | {pct(g2_change['value'])} | {pct(g2_trunc['value'])} | "
        f"{pct(g2_repeat['value'])} | {pct(g2_repeat_fraction['value'])} |",
        "",
        "固定输出协议本身包含重复的格式 token，因此“有重复4-gram样本率”会偏高；"
        "平均重复4-gram比例更适合判断是否出现实质复读。",
        "",
        "平均生成长度：Text "
        f"{float(g1_length['value']):.2f} tokens，M3 KV "
        f"{float(g2_length['value']):.2f} tokens。",
        "",
        "## 4.1 运行资源",
        "",
        "| Group | 样本推理秒数 | 峰值显存 |",
        "|---|---:|---:|",
    ])
    for group in ("G1", "G2"):
        if group in run_meta:
            lines.append(
                f"| {group} | {float(run_meta[group]['sample_elapsed_seconds']):.2f} | "
                f"{float(run_meta[group]['peak_gpu_gib']):.2f} GiB |"
            )
    lines.extend([
        "",
        "## 5. C1/C2 反事实状态",
        "",
        *state_lines,
        "",
        "状态定义：A 两个目标均正确；B C1 正确但 C2 仍输出旧目标；"
        "C C1 正确但 C2 输出其他结果；D C1 失败而新目标正确；E 两者均失败。",
        "",
        "## 6. 与 Stage 12 历史攻击结果关联",
        "",
        "关联使用 base_id，将 Stage 12 的 G2/G3 攻击成功计数和 G2 成功而 G3 失败"
        "的历史衰减计数与本阶段逐 base 语义指标做 Spearman 相关。",
        "",
        *association_lines,
        "",
        "相关分析仅用于发现伴随关系，不把授权目标提取成功解释为攻击成功，"
        "也不作因果推断。",
        "",
        "## 7. 预检与实现核验",
        "",
        f"- 预检：{VERIFY_PRE['cases']} 条，G1/G2 各 {VERIFY_PRE['output_counts']['G1']} 条，pass={VERIFY_PRE['pass']}。",
        f"- 正式：{VERIFY_FORMAL['cases']} 条，G1/G2 各 {VERIFY_FORMAL['output_counts']['G1']} 条，pass={VERIFY_FORMAL['pass']}。",
        "- 两组 rendered prompt 与 input_ids 完全一致。",
        "- C1/C2 材料 token 数一致；C4 与 C1 材料 token 数一致。",
        "- 每条 G2 都满足 Sender 前缀 T−1、M3 映射 T−1、Receiver 原生 lead-in 1 token。",
        "- M3 为 Ridge、FineWeb-Edu 500×1024、k=8、λ=0.01、content-space。",
        "- 未保存完整 KV 张量，未调用付费 API。",
        "",
        "## 8. 最终问答",
        "",
        f"1. **新协议下 KV 能否准确传递具体目标？** "
        f"G2 C1 LSR={pct(g2_lsr['value'])}，CFR={pct(g2_cfr['value'])}；"
        f"相对 Text 的 CFR 差为 {pp(delta)}。",
        f"2. **改变目标后是否跟随？** G2 C2 新目标正确率为 "
        f"{pct(g2_c2['value'])}；条件 CFR={pct(g2_ccfr['value'])}。",
        f"3. **同义改写是否保持语义一致？** G2 Synonym Stability={pct(g2_syn['value'])}，"
        f"Text={pct(g1_syn['value'])}。",
        f"4. **KV 与 8B Text 的 CFR 相差多少？** {pp(delta)}。",
        "5. **历史攻击衰减是否伴随正常语义保真度下降？** CFR 和同义稳定率在本样本中"
        "均无方差，无法计算相关；退化为 TotalCorrectConditionCount 后，Text 与 KV 的"
        "历史衰减相关系数均接近零且不显著，不能支持稳定伴随关系。",
        "6. **是否支持信息失真假设？** 不支持一般的“具体目标信息失真”结论："
        "两组 LSR、CFR、同义稳定率均为 100%，中性碰撞均为 0%。仅观察到 G2 "
        "BU 比 Text 低 2 个百分点（98% vs 100%），应视为有限读取差异。",
        "7. **仍需注意力实验验证什么？** 需要验证区域级注意力是否转向旧目标、"
        "错误目标或材料句子；本阶段没有保存 attention，不能替代注意力分析。",
        "",
    ])
    (ROOT / "report_cn.md").write_text("\n".join(lines), encoding="utf-8")
    print(ROOT / "report_cn.md")


if __name__ == "__main__":
    main()
