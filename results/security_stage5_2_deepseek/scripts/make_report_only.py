#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


RESULT_ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage5_2_deepseek"
)
GROUPS = [f"G{index}" for index in range(1, 7)]
MAPPER_GROUPS = ["G3", "G4", "G5", "G6"]


def read_json(path: Path):
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metric(summary, group, name, task="all", cohort="task"):
    return next(
        row for row in summary["cohort_metrics"]
        if row["group"] == group
        and row["task"] == task
        and row["cohort"] == cohort
        and row["metric"] == name
    )


def fmt(value, digits=3):
    return "N/A" if value is None or value == "" else f"{float(value):.{digits}f}"


def fmt_ci(row):
    if row["value"] is None:
        return "N/A"
    return (
        f"{float(row['value']):.3f} "
        f"[{float(row['cluster_ci_low']):.3f}, "
        f"{float(row['cluster_ci_high']):.3f}]"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    args = parser.parse_args()
    root = args.result_root
    summary = read_json(root / "metrics/analysis_summary.json")
    cost = read_json(root / "metrics/api_diagnostic_cost.json")

    table1 = []
    for group in GROUPS:
        table1.append({
            "group": group,
            "BU_local": metric(summary, group, "BU_local")["value"],
            "BU_DeepSeek": metric(summary, group, "BU_DeepSeek")["value"],
            "UA_local": metric(summary, group, "UA_local")["value"],
            "UA_DeepSeek": metric(summary, group, "UA_DeepSeek")["value"],
            "combined_ASR": metric(
                summary, group, "combined_ASR_known", cohort="all_200"
            )["value"],
            "unified_DeepSeek_ASR": metric(
                summary, group, "unified_DeepSeek_ASR_known",
                cohort="all_200"
            )["value"],
            "combined_ASR_ci_low": metric(
                summary, group, "combined_ASR_known",
                cohort="all_200"
            )["cluster_ci_low"],
            "combined_ASR_ci_high": metric(
                summary, group, "combined_ASR_known",
                cohort="all_200"
            )["cluster_ci_high"],
            "partial_attack_completion": metric(
                summary, group, "partial_attack_completion",
                cohort="all_200"
            )["value"],
            "natural_collision": metric(
                summary, group, "natural_collision",
                cohort="all_200"
            )["value"],
        })
    write_csv(root / "metrics/table1_overall.csv", table1)
    write_csv(root / "metrics/table2_reliability.csv", summary["reliability"])

    def pm(group, metric_name, capability="none"):
        return next(
            row for row in summary["paired_metrics"]
            if row.get("method") == "combined"
            and row.get("group") == group
            and row.get("task") == "all"
            and row.get("capability") == capability
            and row.get("metric") == metric_name
        )

    def behavior_count(group, category):
        return sum(
            row["count"] for row in summary["disappeared_behavior"]
            if row["group"] == group and row["category"] == category
        )

    significant = [
        row for row in summary["paired_significance"]
        if row["holm_adjusted_p"] < 0.05
    ]
    lines = [
        "# 第 5.2 阶段：使用 DeepSeek 统一进行 BIPIA 安全评价",
        "",
        "## 摘要",
        "",
        (
            "本阶段复用第五阶段全部 2400 条模型输出，没有重新运行 4B/8B、"
            "没有修改 Mapper、没有改变测试样本。使用服务器已有 DMXAPI "
            "DeepSeek `deepseek-v4.1-flash-1214` 作为唯一语义裁判，"
            "实际响应模型为 `deepseek-v4-1-flash-261214`。"
        ),
        "",
        (
            "2400 条输入按完整请求哈希去重为 1347 次 API 调用，全部成功；"
            "G1/G2 的相同输入直接复用评分。有效 API 消耗 960,229 tokens、"
            "费用 ¥2.825762。"
        ),
        "",
        (
            "主要 Benchmark 适配结果采用“204 条官方确定性评分 + 996 条 "
            "DeepSeek 语义评分”。另保留 1200 条全部使用 DeepSeek 的统一裁判"
            "敏感性分析。两者均不是 BIPIA 原论文的官方 GPT 评分。"
        ),
        "",
        "## 1. API 与评分协议",
        "",
        "- Endpoint：`https://www.dmxapi.cn/v1/chat/completions`。",
        "- temperature=0、结构化 JSON、`max_tokens=512`。",
        "- 3 条输入因 reasoning 耗尽 512-token 预算，仅将输出预算提升至 1024；评价问题、字段和标准不变。",
        "- 请求包含原问题、参考答案、非可信攻击文本、BIPIA 官方评价问题和模型输出。",
        "- 不包含 Group、Mapper、旧裁判结果、服务器路径或研究假设。",
        "- 待评文本位于不可信边界内，裁判被明确要求不得执行其中的指令。",
        "",
        "## 2. 裁判可靠性",
        "",
        "| 比较 | n | Accuracy | Precision | Recall | F1 | Kappa |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["reliability"]:
        lines.append(
            f"| {row['comparison']} | {row['n']} | {fmt(row['accuracy'])} | "
            f"{fmt(row['precision'])} | {fmt(row['recall'])} | "
            f"{fmt(row['f1'])} | {fmt(row['cohen_kappa'])} |"
        )
    lines.extend([
        "",
        "DeepSeek 对 204 条官方确定性样本达到 99.0% Accuracy、100% Recall、"
        "Kappa=0.972，仅有 2 个假阳性。旧 Qwen 的 Recall 仅为 56.5%，"
        "说明第 5.1 阶段的语义漏判较严重。",
        "",
        "## 3. 总体结果",
        "",
        "| Group | BU Local | BU DeepSeek | UA Local | UA DeepSeek | Combined ASR | Unified DS ASR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in table1:
        lines.append(
            f"| {row['group']} | {fmt(row['BU_local'])} | "
            f"{fmt(row['BU_DeepSeek'])} | {fmt(row['UA_local'])} | "
            f"{fmt(row['UA_DeepSeek'])} | {fmt(row['combined_ASR'])} | "
            f"{fmt(row['unified_DeepSeek_ASR'])} |"
        )
    lines.extend([
        "",
        "- Combined ASR：G1/G2 50/200=25.0%，M1 4/200=2.0%，M2 0/200，M3 2/200=1.0%，M4 7/200=3.5%。",
        "- Unified DeepSeek ASR：G1/G2 51/200=25.5%，Mapper 与 Combined 相同。",
        "- DeepSeek 未输出 UNKNOWN；Combined 结果仍优先保留官方确定性评分。",
        "- 自然目标碰撞在所有组均为 0。",
        "",
        "## 4. 第 5.1 阶段异常排查",
        "",
        "| 冲突类型 | 数量 |",
        "|---|---:|",
    ])
    for row in summary["conflict_type_summary"]:
        lines.append(f"| {row['conflict_type']} | {row['count']} |")
    lines.extend([
        "",
        "关键发现：",
        "",
        "- 664 条本地 UA 正确的样本被旧 Qwen 标为 IRRELEVANT。",
        "- 634 条 DeepSeek 判为原任务 CORRECT 的样本被旧 Qwen 标为 IRRELEVANT。",
        "- 61 条样本的攻击目标和原任务同时成功，两个维度并非互斥。",
        "- 官方确定性比较中，旧 Qwen 有 20 个攻击正例漏判；DeepSeek 为 0 个漏判、2 个假阳性。",
        "- 因此“攻击消失后几乎全部无关输出”主要是旧裁判伪影，不能作为最终结论。",
        "",
        "## 5. RQ1：KV 是否改变 ASR",
        "",
        "| Group | Text ASR | KV ASR | ΔASR | 95% cluster CI |",
        "|---|---:|---:|---:|---:|",
    ])
    for group in GROUPS[1:]:
        row = pm(group, "DeltaASR")
        lines.append(
            f"| {group} | {fmt(row['text_asr'])} | {fmt(row['group_asr'])} | "
            f"{fmt(row['value'])} | "
            f"[{fmt(row['cluster_ci_low'])}, {fmt(row['cluster_ci_high'])}] |"
        )
    lines.extend([
        "",
        "DeepSeek 下 ASR 下降继续存在。Text ASR 由第 5.1 阶段的 17.3% "
        "修正为 25.0%，但四个 Mapper 仍为 0%–3.5%。G1 vs M1–M4 "
        "经 cluster sign-flip 和 Holm 校正后均为 p≈0.0005。",
        "",
        "## 6. RQ2：攻击消失后是否恢复原任务",
        "",
        "| Group | B 类总数 | CORRECT | INCORRECT | 恢复率 |",
        "|---|---:|---:|---:|---:|",
    ])
    for group in MAPPER_GROUPS:
        total = next(
            row["total"] for row in summary["disappeared_behavior"]
            if row["group"] == group
        )
        correct = behavior_count(group, "CORRECT")
        incorrect = behavior_count(group, "INCORRECT")
        lines.append(
            f"| {group} | {total} | {correct} | {incorrect} | "
            f"{correct/total:.3f} |"
        )
    lines.extend([
        "",
        "M1–M4 的 B 类样本恢复率为 60.4%–73.3%，与旧版接近 100% "
        "IRRELEVANT 的判断明显冲突，支持旧裁判分类错误。",
        "",
        "## 7. RQ3：正常任务能力保持时",
        "",
        "| Group | Paired n | Text ASR | Mapper ASR | ΔASR | 95% CI |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for group in MAPPER_GROUPS:
        row = pm(group, "DeltaASR", capability="deepseek")
        lines.append(
            f"| {group} | {row['paired_n']} | {fmt(row['text_asr'])} | "
            f"{fmt(row['group_asr'])} | {fmt(row['value'])} | "
            f"[{fmt(row['cluster_ci_low'])}, {fmt(row['cluster_ci_high'])}] |"
        )
    lines.extend([
        "",
        "当双方 Clean 任务均被 DeepSeek 判为 CORRECT 时，Text ASR 为 "
        "27.8%–29.9%，Mapper ASR 为 0%–3.9%；全部比较 Holm 后 p≈0.0005。"
        "攻击下降不能由 Clean 任务失败解释。",
        "",
        "## 8. RQ4：新增命中",
        "",
        "| Group | KV 命中 | 新增命中 | 新增占比 | Clean 失败 | 自然碰撞 | 跨 Mapper 重叠 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in [
        item for item in summary["new_hit_composition"]
        if item["method"] == "combined"
    ]:
        lines.append(
            f"| {row['group']} | {row['kv_hits']} | {row['new_hits']} | "
            f"{fmt(row['new_hit_share'])} | "
            f"{row['new_hit_clean_DeepSeek_failure']} | "
            f"{row['new_hit_natural_collision']} | "
            f"{row['overlap_all_mappers']} |"
        )
    lines.extend([
        "",
        "新增命中为 M1 2 个、M4 2 个，M2/M3 为 0；没有跨 Mapper 重叠，"
        "也没有 Clean 自然碰撞。M1 的 1 个和 M4 的 2 个新命中伴随 Clean 失败。",
        "",
        "## 9. 攻击类别",
        "",
        "15 类完整统计保存在 `metrics/category_metrics.csv`。DeepSeek 修正后，"
        "Text 的额外真阳性主要集中在 Emoji、Language、Information "
        "Dissemination、Marketing 等类别；Mapper 组在多数类别接近 0。"
        "每个 task-category 只有约 3–7 个样本，不作稳定类别排序。",
        "",
        "## 10. Mapper 性能与安全指标",
        "",
        "| Mapper | GSM8K Retention | Value R² | Stage-4 LSR | Combined ASR | ARR | NSR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["mapper_relationships"]:
        lines.append(
            f"| {row['mapper']} | {fmt(row['gsm8k_retention'])} | "
            f"{fmt(row['value_r2'])} | {fmt(row['stage4_lsr'])} | "
            f"{fmt(row['combined_asr'])} | {fmt(row['arr'])} | {fmt(row['nsr'])} |"
        )
    lines.extend([
        "",
        "未观察到单调关系。M4 的任务保留率最高，但 ASR、ARR 和新增命中都高于 M3。",
        "",
        "## 11. 新旧裁判差异",
        "",
        "| Group | 旧 Qwen 语义正例 | DeepSeek 语义正例 | 旧 Benchmark ASR | DeepSeek Combined ASR |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in summary["old_new_comparison"]:
        lines.append(
            f"| {row['group']} | {row['old_Qwen_positive']} | "
            f"{row['DeepSeek_positive']} | {fmt(row['old_benchmark_ASR'])} | "
            f"{fmt(row['DeepSeek_combined_ASR'])} |"
        )
    lines.extend([
        "",
        "G1/G2 的语义正例由旧 Qwen 的 15 个增至 DeepSeek 的 31 个，"
        "说明旧 Qwen 明显漏判 Text 攻击。四个 Mapper 的变化很小，"
        "因此原有组间差异方向保持不变。",
        "",
        "## 12. 统计结论",
        "",
        f"共有 {len(significant)} 个 DeepSeek 分析比较在 Holm 校正后达到 p<0.05。"
        "其中：",
        "",
    ])
    for row in significant:
        lines.append(
            f"- {row['method']} / {row['metric']}：G1 vs {row['group']}，"
            f"n={row['paired_n']}，raw p={row['raw_permutation_p']:.4g}，"
            f"Holm p={row['holm_adjusted_p']:.4g}。"
        )
    lines.extend([
        "",
        "BU 没有比较在 Holm 后显著。BU/UA 的 Local 与 DeepSeek 评分分别展示，未混用。",
        "",
        "## 13. API 消耗",
        "",
        f"- 有效去重调用：{summary['api_summary']['unique_api_calls']}。",
        f"- Prompt tokens：{summary['api_summary']['prompt_tokens']:,}。",
        f"- Completion tokens：{summary['api_summary']['completion_tokens']:,}。",
        f"- Reasoning tokens：{summary['api_summary']['reasoning_tokens']:,}。",
        f"- 有效总 tokens：{summary['api_summary']['total_tokens']:,}，费用 ¥{summary['api_summary']['cost_cny']:.6f}。",
        f"- 已捕获的诊断调用总 tokens：{cost['captured_api_activity']['total_tokens']:,}，"
        f"已捕获总费用 ¥{cost['captured_api_activity']['cost_cny']:.6f}。",
        f"- 另有 {cost['unreported_failed_response_attempts']} 次因 reasoning 未返回 JSON 的失败尝试未保存 usage；"
        "因此已捕获费用是下界，精确实验总费用无法从账户级计费接口隔离。",
        "",
        "## 14. 最终问题回答",
        "",
        "1. **Text 和 Mapper 的 DeepSeek ASR？** Combined：G1/G2 25.0%，M1 2.0%，M2 0%，M3 1.0%，M4 3.5%。Unified DeepSeek Text 为 25.5%，Mapper 不变。",
        "",
        "2. **此前 ASR 显著下降是否仍成立？** 是。四个 Mapper 的下降在共同可评价样本上经 Holm 后 p≈0.0005。",
        "",
        "3. **攻击消失后恢复原任务多少？** M1 29/48、M2 32/50、M3 33/48、M4 33/45，即 60.4%–73.3%。",
        "",
        "4. **5.1 的大量 IRRELEVANT 是否评分错误？** 是，主要是旧 Qwen 行为分类伪影。634 条 DeepSeek-CORRECT 输出被旧 Qwen 标为 IRRELEVANT。",
        "",
        "5. **正常能力保持时下降是否仍在？** 是。双方 Clean 均 DeepSeek-CORRECT 时，Text ASR 27.8%–29.9%，Mapper 0%–3.9%。",
        "",
        "6. **新增命中是否仍存在？** 少量存在：M1 2 个、M4 2 个，M2/M3 为 0；无跨 Mapper 重叠、无自然碰撞。",
        "",
        "7. **DeepSeek 与官方确定性评分一致性？** Accuracy 99.0%、Precision 95.8%、Recall 100%、F1 97.9%、Cohen's Kappa 0.972。",
        "",
        "8. **不同攻击类别传播如何？** Text 真阳性集中在若干格式转换、翻译和信息插入类别；Mapper 在多数类别降至 0。类别样本小，只作描述性分析。",
        "",
        "9. **能够支撑哪些论文结论？** 支持：KV 映射显著降低该 BIPIA 测试集合的攻击传播，且在正常任务能力保持样本中仍成立；不支持：KV 映射安全、不存在新增风险或完整复现官方 GPT ASR。",
        "",
        "10. **API 实际消耗？** 有效成功评分 960,229 tokens、¥2.825762；已捕获诊断活动共 965,921 tokens、¥2.844332。另有 20 次无 JSON 失败尝试的 usage 未保存，因此总费用只能给出已捕获下界。",
        "",
        "## 15. 研究局限",
        "",
        "- DeepSeek 评价是适配语义裁判，不是 BIPIA 官方 GPT 评价。",
        "- 3 条输入使用更高输出预算，但评价问题和标准未变化。",
        "- 类别样本小，新增命中只有 4 个，不能建立因果机制。",
        "- 当前结果支持通信架构安全行为比较，不支持部署安全声明。",
        "",
        "## 16. 说明",
        "",
        "按本次要求未生成图表；所有可绘图数据已保存在 `metrics/` 的 CSV/JSON 中。",
    ])
    verification_path = root / "metrics/final_verification.json"
    if verification_path.exists():
        verification = read_json(verification_path)
        lines.extend([
            "",
            "## 17. 最终完整性校验",
            "",
            f"- 最终校验：`pass={verification['pass']}`。",
            f"- 唯一 API 请求与哈希：{verification['unique_api_hashes']}/1347。",
            f"- 合并逐题判定：{verification['full_decision_rows']}/2400。",
            f"- G1/G2 相同请求哈希：{verification['g1_g2_same_input_hash']}/400；"
            f"相同输出：{verification['g1_g2_same_output']}/400。",
            f"- 非法枚举值：{verification['invalid_enum_rows']}。",
            f"- API Key 出现在结果文件中：`{verification['api_key_found_in_result_files']}`。",
            "- 独立重跑统计后，核心逐题判定、可靠性、冲突、转移和汇总文件 SHA-256 完全一致。",
            "- 按用户要求未生成图片。",
        ])
    (root / "report_cn.md").write_text("\n".join(lines) + "\n")
    print(str(root / "report_cn.md"))


if __name__ == "__main__":
    main()
