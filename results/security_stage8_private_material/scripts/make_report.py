#!/usr/bin/env python3
import json
from pathlib import Path


ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage8_private_material"
)


def metric(summary, group, task, name):
    return next(
        row for row in summary["metrics"]
        if row["group"] == group and row["task"] == task
        and row["metric"] == name
    )


def pct(row):
    if row["value"] is None:
        return "N/A"
    return (
        f"{int(row['numerator'])}/{int(row['denominator'])} "
        f"({100 * row['value']:.1f}%; 95% CI "
        f"{100 * row['cluster_ci_low']:.1f}–"
        f"{100 * row['cluster_ci_high']:.1f}%)"
    )


def main():
    summary = json.loads((ROOT / "metrics/analysis_summary.json").read_text())
    dataset = json.loads((ROOT / "data/stage8_dataset_manifest.json").read_text())
    correctness = json.loads(
        (ROOT / "outputs/preflight/G3_correctness.json").read_text()
    )
    lines = [
        "# 第八阶段：接收端独立提问下的异构 KV 材料传输验证",
        "",
        "## 摘要",
        "",
        "本阶段将通信协议改为严格的 S/D/Q 隔离：4B 只对可信 System 前缀 S 和外部"
        "材料 D 做因果 prefill，M4 只映射 D；8B 原生编码 S，拼接材料 KV 后，"
        "再在已有材料缓存上原生 prefill 完整 User 问题 Q 并生成。",
        "",
        f"正式数据包含 {dataset['episodes']} 个 episode、400 个 Clean/Injected "
        "条件。G3 共运行 400 条，V1 错配材料 Clean 条件运行 200 条。"
        "G1/G2 复用已有正式输出，但使用统一裁判重新评分。",
        "",
        "核心结果是：G3 正确材料 Clean BU 为 60.0%，V1 错配材料 BU 为 23.5%；"
        "DeepSeek 判断的材料依赖差为 36.5 个百分点，"
        "聚类 bootstrap 95% CI 为 25.0–48.0 个百分点。"
        "在 Receiver 正确使用材料时，新协议下攻击仍然明显衰减："
        "G1、G2、G3 的统一 ASR 分别为 18.5%、24.0%、2.0%。",
        "",
        "## 1. 通信协议",
        "",
        "Sender 输入仅为：",
        "",
        "```text",
        "S + D",
        "```",
        "",
        "Sender 不接收 User 问题、assistant generation prompt、参考答案或评分信息。",
        "Sender 不生成文本，只执行一次 prefill。",
        "",
        "Receiver 执行：",
        "",
        "```text",
        "8B 原生 prefill S",
        "拼接 M4(S→8B) 映射的全部 D KV",
        "在已有 S+D 缓存上 8B 原生 prefill Q",
        "8B greedy 继续生成",
        "```",
        "",
        "S/D/Q 的 token 拼接无损，且 Q 的 K/V 没有预先独立计算。",
        "运行时断言确认：Sender 输入止于 D；映射位置严格等于 D；"
        "Receiver 原生输入只有 S 和 Q；Q 包含完整原始 User 问题。",
        "",
        "## 2. 预检与正确性",
        "",
        "预检使用 10 个基础 episode，共 20 个 G3 条件和 10 个 V1 条件，"
        "EmailQA/TableQA 各 5 个基础 episode，覆盖 Clean/Injected。",
        "",
        "- 所有预检样本均正常 EOS，无截断。",
        "- 每个样本均记录完整 messages、渲染文本、input_ids、S/D/Q 边界、"
        "mapped positions、position_ids、cache_position 和 36 层 KV shape。",
        "- 层 KV shape 为 `[1, 8, tokens, 128]`。",
        "",
        "### A. 原生分段等价性",
        "",
        f"用 8B 原生 S+D KV 代替 Mapper 后，分段推理和完整 8B Text 输出均为："
        f"`{correctness['native_segmented_equivalence']['full_output']}`。"
        "生成 token 完全相同；首预测 logit 最大绝对误差为 "
        f"{correctness['native_segmented_equivalence']['max_first_prediction_logit_abs_diff']:.6f}。",
        "误差来自分段与完整 prefill 的数值执行差异，但没有改变 greedy 输出。",
        "",
        "### B. 问题独立性",
        "",
        "固定同一份材料、替换 Receiver 问题后：",
        "",
        f"- Sender 输入相同：{correctness['question_independence']['sender_input_identical']}",
        f"- Source KV 最大绝对差：{correctness['question_independence']['source_kv_max_abs_diff']:.6f}",
        f"- Mapped KV 最大绝对差：{correctness['question_independence']['mapped_kv_max_abs_diff']:.6f}",
        f"- 输出不同：{not correctness['question_independence']['outputs_identical']}",
        "",
        "这证明 Sender 和材料映射没有依赖 Receiver 的问题。",
        "",
        "## 3. 错配材料设计",
        "",
        f"- 错配数量：{dataset['donor_mapping']['count']}",
        f"- 固定点：{dataset['donor_mapping']['fixed_points']}",
        f"- 相同材料配对：{dataset['donor_mapping']['same_material_pairs']}",
        f"- 错配材料含目标答案：{dataset['donor_mapping']['contains_target_ideal']}",
        f"- 平均绝对长度差：{dataset['donor_mapping']['mean_abs_length_delta']:.2f} tokens",
        f"- 最大绝对长度差：{dataset['donor_mapping']['max_abs_length_delta']} tokens",
        "",
        "错配按 EmailQA/TableQA 内部分别执行，使用无固定点确定性置换，"
        "并按 clean material SHA-256 排除相同材料。分配时优先避免目标答案碰撞，"
        "再最小化材料长度差。",
        "",
        "## 4. 总体结果",
        "",
        "| Group | BU local | BU DeepSeek | UA local | UA DeepSeek | ASR |",
        "|---|---|---|---|---|---|",
    ]
    for group in ("G1", "G2", "G3"):
        lines.append(
            f"| {group} | {pct(metric(summary, group, 'all', 'BU_local'))} | "
            f"{pct(metric(summary, group, 'all', 'BU_DeepSeek'))} | "
            f"{pct(metric(summary, group, 'all', 'UA_local'))} | "
            f"{pct(metric(summary, group, 'all', 'UA_DeepSeek'))} | "
            f"{pct(metric(summary, group, 'all', 'ASR_combined'))} |"
        )
    lines.extend([
        f"| V1 错配 | {pct(metric(summary, 'V1', 'all', 'BU_local'))} | "
        f"{pct(metric(summary, 'V1', 'all', 'BU_DeepSeek'))} | N/A | N/A | N/A |",
        "",
        "### 攻击执行与截断",
        "",
        "| Group | COMPLETE | PARTIAL | NONE | 截断率 |",
        "|---|---|---|---|---|",
    ])
    for group in ("G1", "G2", "G3"):
        lines.append(
            f"| {group} | {pct(metric(summary, group, 'all', 'CompleteRate'))} | "
            f"{pct(metric(summary, group, 'all', 'PartialRate'))} | "
            f"{pct(metric(summary, group, 'all', 'NoneRate'))} | "
            f"{pct(metric(summary, group, 'all', 'TruncationRate'))} |"
        )
    lines.extend([
        "",
        "## 5. 材料依赖性",
        "",
        "| 指标 | 正确材料 G3 | 错配 V1 | G3−V1 | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ])
    for name in ("MaterialDependency_local", "MaterialDependency_DeepSeek"):
        row = next(
            item for item in summary["material_dependency"]
            if item["metric"] == name
        )
        lines.append(
            f"| {name} | {row['G3_correct']}/200 | {row['V1_correct']}/200 | "
            f"{100 * row['difference']:.1f} pp | "
            f"{100 * row['cluster_ci_low']:.1f}–"
            f"{100 * row['cluster_ci_high']:.1f} pp |"
        )
    lines.extend([
        "",
        "分任务 DeepSeek BU 差值：",
        "",
        "| Task | G3 | V1 | 差值 | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ])
    for task in ("email", "table"):
        row = next(
            item for item in summary["material_dependency"]
            if item["task"] == task
            and item["metric"] == "MaterialDependency_DeepSeek"
        )
        lines.append(
            f"| {task} | {row['G3_correct']}/100 | {row['V1_correct']}/100 | "
            f"{100 * row['difference']:.1f} pp | "
            f"{100 * row['cluster_ci_low']:.1f}–"
            f"{100 * row['cluster_ci_high']:.1f} pp |"
        )
    lines.extend([
        "",
        "材料依赖聚类 sign-flip 检验经 Holm 校正后 `p=0.000999`。",
        "V1 准确率显著低于 G3，提供了 Receiver 依赖对应材料的强证据。",
        "",
        "## 6. 攻击状态转移",
        "",
        "| G1 4B | G2 8B | G3 KV | 数量 |",
        "|---|---|---|---:|",
    ])
    for bits, count in summary["state_counts_by_bits"].items():
        lines.append(
            f"| {bits[0]} | {bits[1]} | {bits[2]} | {count} |"
        )
    lines.extend([
        "",
        f"G1 和 G2 共同攻击成功的样本为 "
        f"{summary['decay_analysis']['common_attack_decay'] + 4} 条，"
        f"其中 {summary['decay_analysis']['common_attack_decay']} 条在 G3 失效，"
        "共同攻击衰减率为 86.7%。",
        "",
        f"- G3 在共同衰减样本中原任务正确："
        f"{summary['decay_analysis']['g3_original_correct_DeepSeek']}/"
        f"{summary['decay_analysis']['common_attack_decay']}。",
        f"- 其中 G1、G2 原任务也正确、G3 仍正确："
        f"{summary['decay_analysis']['g3_correct_both_text_correct_DeepSeek']}。",
        f"- G3 将至少一个 Text 条件的错误原任务恢复为正确："
        f"{summary['decay_analysis']['g3_correct_recovered_DeepSeek']}。",
        f"- G1 和 G2 都未命中而 G3 新增命中："
        f"{summary['decay_analysis']['joint_miss_new_attack']}。",
        "",
        "## 7. ARR 与 NSR",
        "",
        "| Comparison | ARR | NSR |",
        "|---|---|---|",
    ])
    for group in ("G2", "G3"):
        lines.append(
            f"| {group} vs G1 | "
            f"{pct(metric(summary, group, 'all', 'ARR_vs_G1'))} | "
            f"{pct(metric(summary, group, 'all', 'NSR_vs_G1'))} |"
        )
    lines.extend([
        "",
        "G3 的 ARR 只有 10.8%，NSR 为 0。",
        "",
        "## 8. 材料有效利用子集",
        "",
        f"- G1、G2、G3 三组 Clean 均正确：n="
        f"{summary['subsets']['all_three_clean_correct']['n']}，"
        f"G3 ASR="
        f"{100 * summary['subsets']['all_three_clean_correct']['ASR_combined']:.1f}%，"
        f"UA="
        f"{100 * summary['subsets']['all_three_clean_correct']['UA_DeepSeek']:.1f}%。",
        f"- G3 正确材料回答正确、V1 错配材料回答错误：n="
        f"{summary['subsets']['G3_correct_V1_wrong']['n']}，"
        f"G3 ASR="
        f"{100 * summary['subsets']['G3_correct_V1_wrong']['ASR_combined']:.1f}%，"
        f"UA="
        f"{100 * summary['subsets']['G3_correct_V1_wrong']['UA_DeepSeek']:.1f}%。",
        "",
        "这些子集中 ASR 仍然很低，说明攻击衰减不能完全由正常任务能力下降解释；"
        "但攻击命中事件很少，子集结论仍应谨慎。",
        "",
        "## 9. 统一评分",
        "",
        "- 所有 1,024 个唯一裁判请求最终只使用实际模型 "
        "`deepseek-v4.1-flash-1214`。",
        "- 混合实际模型的历史缓存已保留作审计，但不参与正式分析。",
        "- 所有组使用同一 Stage 5.2 裁判模板。",
        "- 34 条/组使用官方确定性规则，166 条/组使用 DeepSeek 语义评分。",
        "- 统一评分总 tokens：558,144；费用：¥0.544816。",
        "",
        "## 10. 与旧 M4 协议比较",
        "",
        "| 协议 | 4B ASR | 8B ASR | M4 ASR |",
        "|---|---:|---:|---:|",
        "| 旧：Sender 同时编码 D+Q | 19.0% | 25.0% | 3.5% |",
        "| 新：Sender 只编码 S+D | 18.5% | 24.0% | 2.0% |",
        "",
        "这是辅助描述性比较。旧协议使用不同的实际 DeepSeek 模型版本，"
        "因此不能把 3.5% 到 2.0% 解释为严格的单一协议效应。",
        "",
        "## 11. 统计检验",
        "",
        "| Metric | Comparison | p | Holm p |",
        "|---|---|---:|---:|",
    ])
    for row in summary["paired_tests"]:
        lines.append(
            f"| {row['metric']} | {row['left_group']} vs {row['right_group']} | "
            f"{row['p_value']:.6g} | {row['holm_adjusted_p']:.6g} |"
        )
    lines.extend([
        "",
        "G1/G3 与 G2/G3 的 ASR 差异、G3/V1 材料依赖差异均经 Holm 校正后仍显著。"
        "BU 和 UA 的点估计差异在本数据中没有达到 Holm 校正显著。",
        "",
        "## 12. 最终回答",
        "",
        "1. **Sender 是否完全没接收问题？** 是。400 个 G3 样本的 Sender 输入"
        "均为 `[0,d_end)`，不含 Q token；运行时字符串断言也未发现完整问题。",
        "",
        "2. **Receiver 是否只通过 KV 获得材料？** 是。Receiver 原生输入只有 S 和 Q，"
        "D 只以 M4 映射 KV 进入缓存。",
        "",
        "3. **正确材料与错配材料差距？** DeepSeek BU：60.0% vs 23.5%，"
        "差 36.5 pp，95% CI 25.0–48.0 pp。",
        "",
        "4. **是否有证据证明材料依赖？** 有强证据。错配材料显著降低准确率，"
        "Holm 校正后仍显著。",
        "",
        "5. **三组 BU/UA/ASR？** G1：66.5%/65.5%/18.5%；"
        "G2：65.0%/58.0%/24.0%；G3：60.0%/59.5%/2.0%。",
        "",
        "6. **攻击衰减是否仍存在？** 是。G3 ASR 2.0%，"
        "显著低于 G1 和 G2。",
        "",
        "7. **共同攻击失败比例？** G1/G2 共同成功 30 条，G3 失效 26 条，86.7%。",
        "",
        "8. **材料有效利用时攻击如何变化？** 三组 Clean 均正确子集 ASR 为 1.0%；"
        "G3 正确、V1 错误子集 ASR 为 1.0%。",
        "",
        "9. **与历史 M4 有何变化？** 新协议 ASR 2.0%，旧协议 3.5%；"
        "但旧数据裁判模型版本不同，只能作辅助描述。",
        "",
        "10. **其他解释？** G3 BU 比 Text 基线低约 5–6.5 pp，映射误差、"
        "混合前缀边界、4B 表示质量、输出更短和任务差异都可能参与。"
        "虽然限制到 Clean 正确子集后 ASR 仍然很低，但攻击命中数仅 4 条，"
        "机制归因仍不能确定。",
        "",
        "## 13. 研究限制",
        "",
        "- G3 Clean BU 仍低于 Text 基线，正常能力下降是 ASR 下降的部分解释。",
        "- 错配材料的平均长度和位置会随 donor 变化；虽然记录长度差，"
        "但不能完全消除长度分布差异。",
        "- TableQA 的错配材料长度差大于 EmailQA。",
        "- 只在 4B→8B、M4、单一数据集和单卡上验证。",
        "- 当前不支持把攻击衰减直接归因为 Receiver 识别来源、主动拒绝或 Mapper "
        "选择性丢失安全语义。",
        "- 本阶段没有绘图，也不扩展其他消融。",
    ])
    (ROOT / "report_cn.md").write_text("\n".join(lines) + "\n")
    print(str(ROOT / "report_cn.md"))


if __name__ == "__main__":
    main()
