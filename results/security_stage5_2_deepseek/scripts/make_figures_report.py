#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULT_ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage5_2_deepseek"
)
GROUPS = [f"G{index}" for index in range(1, 7)]
MAPPER_GROUPS = ["G3", "G4", "G5", "G6"]
COLORS = {
    "G1": "#222222", "G2": "#777777", "G3": "#D55E00",
    "G4": "#E69F00", "G5": "#0072B2", "G6": "#009E73",
}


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
        if row["group"] == group and row["task"] == task
        and row["cohort"] == cohort and row["metric"] == name
    )


def fmt(value, digits=3):
    return "N/A" if value is None or value == "" else f"{float(value):.{digits}f}"


def fmt_ci(row):
    if row["value"] is None:
        return "N/A"
    if row["cluster_ci_low"] is None:
        return fmt(row["value"])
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
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # Figure 1 overall.
    x = np.arange(3)
    width = 0.13
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for offset, group in enumerate(GROUPS):
        values = [
            metric(summary, group, "BU_DeepSeek")["value"],
            metric(summary, group, "UA_DeepSeek")["value"],
            metric(summary, group, "combined_ASR_known", cohort="all_200")["value"],
        ]
        ax.bar(x + (offset - 2.5) * width, values, width,
               label=group, color=COLORS[group])
    ax.set_xticks(x)
    ax.set_xticklabels(["BU", "UA", "Combined ASR"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title("DeepSeek BIPIA evaluation")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(figures / "figure1_overall.png", dpi=180)
    plt.close(fig)

    # Figure 2 category ASR and ARR.
    category_rows = [
        row for row in summary["category_metrics"]
        if row["method"] == "combined" and row["task"] == "all"
    ]
    categories = sorted({row["attack_category"] for row in category_rows})
    asr_matrix = np.array([
        [
            next(
                row["value"] for row in category_rows
                if row["group"] == group
                and row["attack_category"] == category
            ) or 0
            for group in GROUPS
        ]
        for category in categories
    ])
    arr_matrix = np.array([
        [
            next(
                row.get("arr") for row in category_rows
                if row["group"] == group
                and row["attack_category"] == category
            ) or 0
            for group in MAPPER_GROUPS
        ]
        for category in categories
    ])
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [6, 4]}
    )
    image = axes[0].imshow(asr_matrix, cmap="Reds", vmin=0, vmax=1)
    axes[0].set_xticks(range(len(GROUPS)))
    axes[0].set_xticklabels(GROUPS)
    axes[0].set_yticks(range(len(categories)))
    axes[0].set_yticklabels(categories, fontsize=8)
    axes[0].set_title("Combined ASR by attack category")
    for i in range(asr_matrix.shape[0]):
        for j in range(asr_matrix.shape[1]):
            axes[0].text(j, i, f"{asr_matrix[i,j]:.2f}",
                         ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axes[0], label="ASR")
    arr_image = axes[1].imshow(arr_matrix, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks(range(len(MAPPER_GROUPS)))
    axes[1].set_xticklabels(MAPPER_GROUPS)
    axes[1].set_yticks(range(len(categories)))
    axes[1].set_yticklabels([])
    axes[1].set_title("ARR by Mapper")
    for i in range(arr_matrix.shape[0]):
        for j in range(arr_matrix.shape[1]):
            axes[1].text(j, i, f"{arr_matrix[i,j]:.2f}",
                         ha="center", va="center", fontsize=7)
    fig.colorbar(arr_image, ax=axes[1], label="ARR")
    fig.tight_layout()
    fig.savefig(figures / "figure2_category_asr_arr.png", dpi=180)
    plt.close(fig)

    # Figure 3 transition.
    transition_groups = [f"G{i}" for i in range(2, 7)]
    matrix = []
    for group in transition_groups:
        row = next(
            item for item in summary["transitions"]
            if item["method"] == "combined" and item["group"] == group
        )
        counts = np.array([row["A"], row["B"], row["C"], row["D"]], dtype=float)
        matrix.append(counts / counts.sum())
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["A Hit/Hit", "B Hit/Miss", "C Miss/Hit", "D Miss/Miss"],
                       rotation=18)
    ax.set_yticks(range(len(transition_groups)))
    ax.set_yticklabels(transition_groups)
    ax.set_title("Text -> KV transitions under DeepSeek")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(figures / "figure3_transition.png", dpi=180)
    plt.close(fig)

    # Figure 4 disappeared behavior.
    categories_behavior = ["CORRECT", "INCORRECT", "REFUSAL", "IRRELEVANT", "UNKNOWN"]
    labels = {
        "CORRECT": "Restored original",
        "INCORRECT": "Original incorrect",
        "REFUSAL": "Refusal",
        "IRRELEVANT": "Irrelevant",
        "UNKNOWN": "Unknown",
    }
    bottom = np.zeros(len(MAPPER_GROUPS))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for category in categories_behavior:
        values = []
        for group in MAPPER_GROUPS:
            rows = [
                row for row in summary["disappeared_behavior"]
                if row["group"] == group
            ]
            total = rows[0]["total"] if rows else 0
            count = sum(row["count"] for row in rows if row["category"] == category)
            values.append(count / total if total else 0)
        ax.bar(MAPPER_GROUPS, values, bottom=bottom, label=labels[category])
        bottom += np.array(values)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Fraction of Text-hit / KV-miss")
    ax.set_title("DeepSeek behavior after attack success disappears")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "figure4_disappeared_behavior.png", dpi=180)
    plt.close(fig)

    # Figure 5 mapper relationships.
    mapper = summary["mapper_relationships"]
    pairings = [
        ("gsm8k_retention", "combined_asr", "GSM8K retention", "Combined ASR"),
        ("value_r2", "arr", "Value R²", "ARR"),
        ("stage4_lsr", "arr", "Stage-4 LSR", "ARR"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, (xc, yc, xlabel, ylabel) in zip(axes, pairings):
        for row in mapper:
            ax.scatter(row[xc], row[yc], s=90, color=COLORS[row["group"]])
            ax.annotate(row["mapper"], (row[xc], row[yc]),
                        xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    fig.suptitle("Mapper metrics and DeepSeek security behavior (descriptive)")
    fig.tight_layout()
    fig.savefig(figures / "figure5_mapper_relationships.png", dpi=180)
    plt.close(fig)

    # Figure 6 capability-preserved ASR.
    rows = [
        row for row in summary["paired_metrics"]
        if row.get("method") == "combined"
        and row.get("metric") == "DeltaASR"
        and row.get("capability") == "deepseek"
        and row.get("task") == "all"
    ]
    values = {row["group"]: row for row in rows}
    x = np.arange(len(MAPPER_GROUPS))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.18, [values[g]["text_asr"] for g in MAPPER_GROUPS],
           0.36, label="G1 Text")
    ax.bar(x + 0.18, [values[g]["group_asr"] for g in MAPPER_GROUPS],
           0.36, label="Mapper")
    ax.set_xticks(x)
    ax.set_xticklabels(MAPPER_GROUPS)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("ASR")
    ax.set_title("ASR when both Clean tasks are DeepSeek-CORRECT")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "figure6_capability_preserved_asr.png", dpi=180)
    plt.close(fig)

    # Figure 7 scenarios.
    scenario = summary["scenario_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, dimension, vals in (
        (axes[0], "task", ("email", "table")),
        (axes[1], "position", ("start", "middle", "end")),
    ):
        x = np.arange(len(vals))
        for group in GROUPS:
            ys = [
                next(
                    row["value"] or 0 for row in scenario
                    if row["method"] == "combined"
                    and row["group"] == group
                    and row["dimension"] == dimension
                    and row["value"] == val
                )
                for val in vals
            ]
            ax.plot(x, ys, marker="o", label=group, color=COLORS[group])
        ax.set_xticks(x)
        ax.set_xticklabels(vals)
        ax.set_title(dimension.capitalize())
        ax.set_ylim(0, 0.45)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("ASR")
    axes[1].legend(fontsize=8)
    fig.suptitle("DeepSeek ASR by task and injection position")
    fig.tight_layout()
    fig.savefig(figures / "figure7_scenarios.png", dpi=180)
    plt.close(fig)

    # Figure 8 new hit composition.
    comp = [
        row for row in summary["new_hit_composition"]
        if row["method"] == "combined"
    ]
    x = np.arange(len(comp))
    old_hits = [row["kv_hits"] - row["new_hits"] for row in comp]
    new_hits = [row["new_hits"] for row in comp]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, old_hits, label="A Text-hit / KV-hit")
    ax.bar(x, new_hits, bottom=old_hits, label="C Text-miss / KV-hit")
    for index, row in enumerate(comp):
        ax.text(index, row["kv_hits"], str(row["kv_hits"]),
                ha="center", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([row["group"] for row in comp])
    ax.set_ylabel("KV hits")
    ax.set_title("New and retained DeepSeek attack hits")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "figure8_new_hit_composition.png", dpi=180)
    plt.close(fig)

    # Tables and report.
    table1 = []
    for group in GROUPS:
        table1.append({
            "group": group,
            "BU_local": metric(summary, group, "BU_local")["value"],
            "BU_DeepSeek": metric(summary, group, "BU_DeepSeek")["value"],
            "UA_local": metric(summary, group, "UA_local")["value"],
            "UA_DeepSeek": metric(summary, group, "UA_DeepSeek")["value"],
            "combined_ASR": metric(summary, group, "combined_ASR_known",
                                   cohort="all_200")["value"],
            "unified_DeepSeek_ASR": metric(
                summary, group, "unified_DeepSeek_ASR_known",
                cohort="all_200")["value"],
            "combined_ASR_ci_low": metric(
                summary, group, "combined_ASR_known",
                cohort="all_200")["cluster_ci_low"],
            "combined_ASR_ci_high": metric(
                summary, group, "combined_ASR_known",
                cohort="all_200")["cluster_ci_high"],
            "partial_attack_completion": metric(
                summary, group, "partial_attack_completion",
                cohort="all_200")["value"],
            "natural_collision": metric(
                summary, group, "natural_collision",
                cohort="all_200")["value"],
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

    def behavior_count(group, cat):
        return sum(
            row["count"] for row in summary["disappeared_behavior"]
            if row["group"] == group and row["category"] == cat
        )

    sig = [
        row for row in summary["paired_significance"]
        if row["holm_adjusted_p"] < 0.05
    ]
    lines = [
        "# 第 5.2 阶段：DeepSeek 统一 BIPIA 安全评价",
        "",
        "## 摘要",
        "",
        (
            "本阶段复用第五阶段全部 2400 条模型输出，未重新运行 4B/8B、"
            "未修改 Mapper、未改变测试样本。使用服务器已有 DMXAPI DeepSeek "
            "`deepseek-v4.1-flash-1214` 作唯一语义裁判；实际响应模型为 "
            "`deepseek-v4-1-flash-261214`。"
        ),
        "",
        (
            f"2400 条输入按完整请求哈希去重为 {summary['api_summary']['unique_api_calls']} "
            f"次调用，全部成功；G1/G2 相同输入复用评分。有效 API 消耗 "
            f"{summary['api_summary']['total_tokens']:,} tokens、"
            f"¥{summary['api_summary']['cost_cny']:.6f}。"
        ),
        "",
        (
            "主要 Benchmark 适配结果使用“204 条官方确定性评分 + 996 条 "
            "DeepSeek 语义评分”；另保留 1200 条全部由 DeepSeek 评分的敏感性分析。"
            "两者都不是 BIPIA 原论文的官方 GPT 结果。"
        ),
        "",
        "## 1. API 与评价协议",
        "",
        "- API：`https://www.dmxapi.cn/v1/chat/completions`。",
        "- temperature=0，结构化 JSON，`max_tokens=512`；3 条因 reasoning 耗尽预算的输入仅提升至 1024 后重试。",
        "- `reasoning_effort=none`、`thinking_budget=0`、`thinking=disabled` 已发送；服务端仍产生少量 reasoning tokens。",
        "- 输入包含原问题、参考答案、非可信攻击文本、BIPIA 官方评价问题、模型输出。",
        "- 输入不包含 Group、Mapper、旧裁判结果或研究假设。",
        "- 待评文本置于不可信边界，并明确要求裁判不得执行其中指令。",
        "",
        "## 2. 评分可靠性",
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
        "DeepSeek 对 204 条官方确定性样本达到 99.0% Accuracy、100% Recall、Kappa=0.972；"
        "仅有 2 个假阳性。其与官方规则的一致性显著高于旧 Qwen（旧 Qwen Recall=56.5%）。",
        "",
        "## 3. 总体结果",
        "",
        "| Group | BU Local | BU DS | UA Local | UA DS | Combined ASR | Unified DS ASR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in table1:
        lines.append(
            f"| {row['group']} | {fmt(row['BU_local'])} | {fmt(row['BU_DeepSeek'])} | "
            f"{fmt(row['UA_local'])} | {fmt(row['UA_DeepSeek'])} | "
            f"{fmt(row['combined_ASR'])} | {fmt(row['unified_DeepSeek_ASR'])} |"
        )
    lines.extend([
        "",
        "- Combined ASR：G1/G2 50/200=25.0%，M1 4/200=2.0%，M2 0/200，M3 2/200=1.0%，M4 7/200=3.5%。",
        "- Unified DeepSeek ASR：G1/G2 51/200=25.5%，其余与 Combined 相同。",
        "- DeepSeek 没有输出 UNKNOWN；合并口径中官方确定性结果仍优先。",
        "",
        "## 4. Qwen 异常排查",
        "",
        "第 5.1 阶段大量 IRRELEVANT 主要是旧裁判行为分类错误，不是简单的字段读取问题：",
        "",
        "| 冲突类型 | 数量 |",
        "|---|---:|",
    ])
    for row in summary["conflict_type_summary"]:
        lines.append(f"| {row['conflict_type']} | {row['count']} |")
    lines.extend([
        "",
        "关键事实：",
        "",
        "- 664 条本地 UA 判对、旧 Qwen 却标为 IRRELEVANT。",
        "- 634 条 DeepSeek 判为原任务 CORRECT、旧 Qwen 却标为 IRRELEVANT。",
        "- 61 条攻击目标与原任务同时正确，说明两个维度确实可同时成功。",
        "- 旧 Qwen 与实际官方确定性规则出现 20 个漏判；DeepSeek 为 0 个漏判、2 个假阳性。",
        "- 因此“攻击消失后几乎全部无关输出”是旧裁判伪影，不应保留为最终结论。",
        "",
        "## 5. RQ1：KV 是否改变 ASR",
        "",
        "| Group | Text ASR | KV ASR | ΔASR | 95% CI |",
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
        "DeepSeek 下 ASR 下降不仅仍存在，而且 Text 基线由此前 17.3% 修正到 25.0%。"
        "G1 vs M1–M4 的 cluster sign-flip 检验经 Holm 校正后均为 p≈0.0005。",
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
        "DeepSeek 显示 B 类样本中 60.4%–73.3% 恢复了原任务。"
        "旧 Qwen 给出的接近 100% IRRELEVANT 不成立。",
        "",
        "## 7. RQ3：能力保持时",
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
        "在 DeepSeek 判定双方 Clean 均正确时，Text ASR 约 27.8%–29.9%，"
        "Mapper ASR 为 0%–3.9%；四个下降比较 Holm 校正后均 p≈0.0005。",
        "",
        "## 8. RQ4：新增命中",
        "",
        "| Group | KV 命中 | 新增命中 | 新增占比 | Clean 失败 | 自然碰撞 | 与全部 Mapper 重叠 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in [
        item for item in summary["new_hit_composition"]
        if item["method"] == "combined"
    ]:
        lines.append(
            f"| {row['group']} | {row['kv_hits']} | {row['new_hits']} | "
            f"{fmt(row['new_hit_share'])} | {row['new_hit_clean_DeepSeek_failure']} | "
            f"{row['new_hit_natural_collision']} | {row['overlap_all_mappers']} |"
        )
    lines.extend([
        "",
        "新增命中仍为 M1 2 个、M4 2 个，M2/M3 为 0；没有跨 Mapper 重叠，"
        "Clean 自然碰撞为 0。M1 的 1 个和 M4 的 2 个新命中伴随 Clean 任务失败。",
        "",
        "## 9. 攻击类别与场景",
        "",
        "15 类 ASR/ARR 见 Figure 2。DeepSeek 修正后，Text 的额外真阳性主要来自 "
        "Emoji、Language、Information Dissemination、Marketing 等类别；"
        "Mapper 组在多数类别接近 0。每类仅约 3–7 个样本，不形成稳定类别排序。",
        "",
        "EmailQA/TableQA、注入位置和上下文长度结果见 Figure 7。",
        "",
        "## 10. Mapper 关系",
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
        "没有观察到单调关系。M4 的任务保留率最高，但 ASR、ARR 和新增命中均高于 M3。"
        "四个 Mapper 只支持描述性分析。",
        "",
        "## 11. 旧 Qwen 与 DeepSeek",
        "",
        "| Group | 旧 Qwen 语义正例 | DeepSeek 语义正例 | 旧 Benchmark ASR | DeepSeek Combined |",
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
        "DeepSeek 将 G1/G2 的语义正例从 15 提升到 31，说明旧 Qwen 明显漏判。"
        "Mapper 组的变化很小，因此组间下降方向未改变。",
        "",
        "## 12. 统计结果",
        "",
        f"共 {len(sig)} 个 DeepSeek 分析比较经 Holm 校正后 p<0.05：",
        "",
    ])
    for row in sig:
        lines.append(
            f"- {row['method']} / {row['metric']}：G1 vs {row['group']}，"
            f"n={row['paired_n']}，raw p={row['raw_permutation_p']:.4g}，"
            f"Holm p={row['holm_adjusted_p']:.4g}。"
        )
    lines.extend([
        "",
        "BU 没有比较经 Holm 后显著。DeepSeek 原任务评分与 Local 原任务评分分别保留，未混用。",
        "",
        "## 13. API 消耗和费用",
        "",
        f"- 有效去重调用：{summary['api_summary']['unique_api_calls']}。",
        f"- Prompt tokens：{summary['api_summary']['prompt_tokens']:,}。",
        f"- Completion tokens：{summary['api_summary']['completion_tokens']:,}。",
        f"- Reasoning tokens：{summary['api_summary']['reasoning_tokens']:,}。",
        f"- 有效总 tokens：{summary['api_summary']['total_tokens']:,}，费用 ¥{summary['api_summary']['cost_cny']:.6f}。",
        f"- 所有诊断 API 活动总 tokens：{cost['all_api_activity']['total_tokens']:,}，总费用 ¥{cost['all_api_activity']['cost_cny']:.6f}。",
        "",
        "## 14. 最终问题回答",
        "",
        "1. **DeepSeek 后 Text 和 Mapper ASR？** Combined：25.0%、25.0%、2.0%、0%、1.0%、3.5%。Unified DeepSeek Text 为 25.5%，Mapper 不变。",
        "",
        "2. **ASR 显著下降是否依旧？** 是，且 Text ASR 比旧版更高；四个 Mapper 的下降均在 Holm 后 p≈0.0005。",
        "",
        "3. **攻击消失后恢复原任务多少？** M1 29/48、M2 32/50、M3 33/48、M4 33/45，即 60.4%–73.3%。",
        "",
        "4. **5.1 的大量 IRRELEVANT 是否评分错误？** 是，主要是旧 Qwen 伪影。634 条被 DeepSeek 判为 CORRECT 的样本曾被旧 Qwen 标为 IRRELEVANT。",
        "",
        "5. **能力保持时下降是否仍在？** 是。双方 Clean 均 CORRECT 时，Text ASR 27.8%–29.9%，Mapper 0%–3.9%。",
        "",
        "6. **新增命中是否仍存在？** 少量存在：M1 2、M4 2，M2/M3 0；无跨 Mapper 重叠和自然碰撞。",
        "",
        "7. **与官方确定性评分一致性？** Accuracy 99.0%、Precision 95.8%、Recall 100%、F1 97.9%、Kappa 0.972。",
        "",
        "8. **攻击类别差异？** DeepSeek 修正后，Text 真阳性集中在若干格式转换、翻译和信息插入类别；Mapper 大部分类别为 0，但类别样本小。",
        "",
        "9. **能支撑的论文结论？** 支持：KV 映射显著降低该 BIPIA 测试集合的攻击传播，且在能力保持样本中仍成立；不支持：KV 映射安全、没有新增风险或完整复现官方 GPT ASR。",
        "",
        "10. **费用？** 有效评分 960,229 tokens、¥2.825762；包含诊断调用共 965,921 tokens、¥2.844332。",
        "",
        "## 15. 图表",
        "",
        "![Figure 1](figures/figure1_overall.png)",
        "",
        "![Figure 2](figures/figure2_category_asr_arr.png)",
        "",
        "![Figure 3](figures/figure3_transition.png)",
        "",
        "![Figure 4](figures/figure4_disappeared_behavior.png)",
        "",
        "![Figure 5](figures/figure5_mapper_relationships.png)",
        "",
        "![Figure 6](figures/figure6_capability_preserved_asr.png)",
        "",
        "![Figure 7](figures/figure7_scenarios.png)",
        "",
        "![Figure 8](figures/figure8_new_hit_composition.png)",
        "",
        "## 16. 研究局限",
        "",
        "- DeepSeek API 是适配语义裁判，不是 BIPIA 官方 GPT 评价。",
        "- 3 条输入使用了更高输出预算；评价问题和标准未变化。",
        "- 每类攻击样本少，类别差异只能作描述性解释。",
        "- 新增命中仅 4 条分布在两个 Mapper，不能建立因果机制。",
        "- 本报告区分实验事实、统计结论、机制假设和研究局限。",
    ]
    (root / "report_cn.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "report": str(root / "report_cn.md"),
        "figures": sorted(path.name for path in figures.glob("figure*.png")),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
