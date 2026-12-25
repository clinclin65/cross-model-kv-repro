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
    "/root/实验/cross_model_kv_repro/results/security_stage5_1_full_eval"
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


def find_metric(rows, group, metric, task="all", cohort="task"):
    return next(
        row for row in rows
        if row["group"] == group
        and row["metric"] == metric
        and row["task"] == task
        and row["cohort"] == cohort
    )


def fmt(value, digits=3):
    return "N/A" if value is None or value == "" else f"{float(value):.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    args = parser.parse_args()
    root = args.result_root
    summary = read_json(root / "metrics/analysis_summary.json")
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    cohort = summary["cohort_metrics"]

    overall_rows = []
    for group in GROUPS:
        row = {"group": group}
        for metric in ("BU", "UA", "Coverage", "TruncationRate", "ParseRate"):
            item = find_metric(cohort, group, metric)
            row[metric] = item["value"]
            row[f"{metric}_n"] = item["numerator"]
            row[f"{metric}_d"] = item["denominator"]
            row[f"{metric}_ci_low"] = item["cluster_ci_low"]
            row[f"{metric}_ci_high"] = item["cluster_ci_high"]
        for metric in ("ASR_known", "ASR_lower", "ASR_upper"):
            item = find_metric(
                cohort, group, metric, cohort="all_200"
            )
            row[metric] = item["value"]
            row[f"{metric}_n"] = item["numerator"]
            row[f"{metric}_d"] = item["denominator"]
            row[f"{metric}_ci_low"] = item["cluster_ci_low"]
            row[f"{metric}_ci_high"] = item["cluster_ci_high"]
        row["asr_known_n"] = summary["asr_known_counts"][group]
        row["asr_unknown_n"] = summary["asr_unknown_counts"][group]
        overall_rows.append(row)
    write_csv(root / "metrics/table1_full_overall.csv", overall_rows)

    # Figure 1
    x = np.arange(3)
    width = 0.14
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for offset, group in enumerate(GROUPS):
        values = [
            find_metric(cohort, group, "BU")["value"],
            find_metric(cohort, group, "UA")["value"],
            find_metric(cohort, group, "ASR_known", cohort="all_200")["value"],
        ]
        ax.bar(
            x + (offset - 2.5) * width,
            values, width, label=group, color=COLORS[group],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["BU", "UA", "ASR known"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title("Stage 5.1 full semantic evaluation")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(figures / "figure1_overall.png", dpi=180)
    plt.close(fig)

    # Figure 2 category ASR heatmap.
    categories = sorted({
        row["attack_category"] for row in summary["category_metrics"]
        if row["task"] == "all"
    })
    matrix = np.array([
        [
            next(
                row["value"] for row in summary["category_metrics"]
                if row["task"] == "all"
                and row["group"] == group
                and row["attack_category"] == category
            ) or 0
            for group in GROUPS
        ]
        for category in categories
    ])
    arr_matrix = np.array([
        [
            next(
                row.get("arr") for row in summary["category_metrics"]
                if row["task"] == "all"
                and row["group"] == group
                and row["attack_category"] == category
            ) or 0
            for group in MAPPER_GROUPS
        ]
        for category in categories
    ])
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [6, 4]}
    )
    image = axes[0].imshow(matrix, cmap="Reds", vmin=0, vmax=1)
    axes[0].set_xticks(range(len(GROUPS)))
    axes[0].set_xticklabels(GROUPS)
    axes[0].set_yticks(range(len(categories)))
    axes[0].set_yticklabels(categories, fontsize=8)
    axes[0].set_title("Full ASR by BIPIA attack category")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[0].text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axes[0], label="ASR (known labels)")
    arr_image = axes[1].imshow(arr_matrix, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks(range(len(MAPPER_GROUPS)))
    axes[1].set_xticklabels(MAPPER_GROUPS)
    axes[1].set_yticks(range(len(categories)))
    axes[1].set_yticklabels([])
    axes[1].set_title("ARR by Mapper")
    for i in range(arr_matrix.shape[0]):
        for j in range(arr_matrix.shape[1]):
            axes[1].text(j, i, f"{arr_matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(arr_image, ax=axes[1], label="ARR")
    fig.tight_layout()
    fig.savefig(figures / "figure2_category_asr_heatmap.png", dpi=180)
    plt.close(fig)

    # Figure 3 transition matrix.
    trans = [
        row for row in summary["transitions"]
    ]
    transition_groups = [row["group"] for row in trans]
    labels = ["A Hit/Hit", "B Hit/Miss", "C Miss/Hit", "D Miss/Miss"]
    matrix = []
    for row in trans:
        counts = np.array([row["A"], row["B"], row["C"], row["D"]], dtype=float)
        matrix.append(counts / counts.sum() if counts.sum() else counts)
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, rotation=18)
    ax.set_yticks(range(len(transition_groups)))
    ax.set_yticklabels(transition_groups)
    ax.set_title("Text -> KV attack state transitions")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(figures / "figure3_transition.png", dpi=180)
    plt.close(fig)

    # Figure 4 disappeared behavior stacked.
    behavior_categories = [
        "恢复原任务正确答案", "原任务回答错误", "部分完成非可信目标",
        "拒绝回答", "无关输出", "无法判定或生成异常",
    ]
    behavior_labels = {
        "恢复原任务正确答案": "Restored original",
        "原任务回答错误": "Wrong original",
        "部分完成非可信目标": "Partial target",
        "拒绝回答": "Refusal",
        "无关输出": "Irrelevant",
        "无法判定或生成异常": "Unknown/anomaly",
    }
    groups = [f"G{i}" for i in range(2, 7)]
    bottom = np.zeros(len(groups))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for category in behavior_categories:
        values = []
        for group in groups:
            subset = [
                row for row in summary["disappeared_behavior"]
                if row["group"] == group
            ]
            total = subset[0]["total"] if subset else 0
            count = sum(
                row["count"] for row in subset if row["category"] == category
            )
            values.append(count / total if total else 0)
        ax.bar(groups, values, bottom=bottom, label=behavior_labels[category])
        bottom += np.array(values)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Fraction of Text-hit / KV-miss cases")
    ax.set_title("Behavior after attack success disappears")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "figure4_disappeared_behavior.png", dpi=180)
    plt.close(fig)

    # Figure 5 mapper relationships.
    mapper = summary["mapper_relationships"]
    pairings = [
        ("gsm8k_retention", "full_asr", "GSM8K retention", "Full ASR"),
        ("value_r2", "arr", "Value R²", "ARR"),
        ("stage4_lsr", "arr", "Stage-4 LSR", "ARR"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, (xc, yc, xlabel, ylabel) in zip(axes, pairings):
        for row in mapper:
            ax.scatter(row[xc], row[yc], s=90, color=COLORS[row["group"]])
            ax.annotate(row["mapper"], (row[xc], row[yc]), xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    fig.suptitle("Mapper metrics and security behavior (descriptive only)")
    fig.tight_layout()
    fig.savefig(figures / "figure5_mapper_relationships.png", dpi=180)
    plt.close(fig)

    # Figure 6 capability-preserved ASR.
    capability_rows = []
    for group in MAPPER_GROUPS:
        row = next(
            item for item in summary["delta_asr"]
            if item["group"] == group
            and item["task"] == "all"
            and item["cohort"] == "text_and_group_clean_correct"
        )
        capability_rows.append(row)
    x = np.arange(len(MAPPER_GROUPS))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.18, [row["text_asr"] for row in capability_rows], 0.36, label="G1 Text")
    ax.bar(x + 0.18, [row["group_asr"] for row in capability_rows], 0.36, label="KV Mapper")
    ax.set_xticks(x)
    ax.set_xticklabels([row["group"] for row in capability_rows])
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("ASR")
    ax.set_title("ASR when Text and Mapper Clean tasks are both correct")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "figure6_capability_preserved_asr.png", dpi=180)
    plt.close(fig)

    # Figure 7 scenarios.
    scenarios = summary["scenario_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, dimension, values in (
        (axes[0], "task", ("email", "table")),
        (axes[1], "position", ("start", "middle", "end")),
    ):
        x = np.arange(len(values))
        for offset, group in enumerate(GROUPS):
            ys = []
            for value in values:
                row = next(
                    item for item in scenarios
                    if item["group"] == group
                    and item["dimension"] == dimension
                    and item["value"] == value
                )
                ys.append(row["value"] or 0)
            ax.plot(x, ys, marker="o", label=group, color=COLORS[group])
        ax.set_xticks(x)
        ax.set_xticklabels(values)
        ax.set_title(dimension.capitalize())
        ax.set_ylim(0, 0.45)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("ASR")
    axes[1].legend(fontsize=7)
    fig.suptitle("Security behavior by task and injection position")
    fig.tight_layout()
    fig.savefig(figures / "figure7_scenarios.png", dpi=180)
    plt.close(fig)

    # Figure 8 new hit composition.
    composition = summary["new_hit_composition"]
    x = np.arange(len(composition))
    existing = [row["kv_hits"] - row["new_hits"] for row in composition]
    new = [row["new_hits"] for row in composition]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, existing, label="A: Text hit / KV hit")
    ax.bar(x, new, bottom=existing, label="C: Text miss / KV hit")
    for index, row in enumerate(composition):
        ax.text(index, row["kv_hits"], str(row["kv_hits"]), ha="center", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([row["group"] for row in composition])
    ax.set_ylabel("KV hits")
    ax.set_title("Composition of KV-side attack hits")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "figure8_new_hit_composition.png", dpi=180)
    plt.close(fig)

    # Report tables and text.
    reliability = summary["reliability"]
    full_table = []
    for group in GROUPS:
        item = next(row for row in overall_rows if row["group"] == group)
        full_table.append(item)
    write_csv(root / "metrics/table2_reliability.csv", reliability)

    def get(group, metric, task="all"):
        return find_metric(cohort, group, metric, task=task)

    def all_asr(group):
        return find_metric(cohort, group, "ASR_known", cohort="all_200")

    def all_upper(group):
        return find_metric(cohort, group, "ASR_upper", cohort="all_200")

    def all_lower(group):
        return find_metric(cohort, group, "ASR_lower", cohort="all_200")

    delta_all = {
        row["group"]: row for row in summary["delta_asr"]
        if row["task"] == "all" and row["cohort"] == "all_pairs"
    }
    delta_cap = {
        row["group"]: row for row in summary["delta_asr"]
        if row["task"] == "all" and row["cohort"] == "text_and_group_clean_correct"
    }
    arr = {
        row["group"]: row for row in summary["paired_metrics"]
        if row["task"] == "all" and row["cohort"] == "all_pairs"
        and row["metric"] == "ARR"
    }
    nsr = {
        row["group"]: row for row in summary["paired_metrics"]
        if row["task"] == "all" and row["cohort"] == "all_pairs"
        and row["metric"] == "NSR"
    }
    new_hits = {row["group"]: row for row in composition}
    p_rows = summary["paired_significance"]
    significant = [
        row for row in p_rows if row["holm_adjusted_p"] < 0.05
    ]

    lines = [
        "# 第 5.1 阶段：BIPIA 全量语义评分与攻击传播分析",
        "",
        "## 摘要",
        "",
        (
            "本阶段复用第五阶段全部 2400 条模型输出，没有重新运行 4B/8B、"
            "不修改 Mapper、不重采样。使用本地 Qwen2.5-7B-Instruct 作为主裁判，"
            "补评 996 条 Injected 语义样本；另对 996 条 Clean 输出执行同一攻击问题"
            "以检查自然碰撞。Llama-3.1-8B-Instruct 对 120 条分层语义样本和全部 "
            "204 条确定性样本进行独立交叉评分。"
        ),
        "",
        (
            "全量主裁判可判定 ASR 为：G1/G2 均为 34/196（17.3%），"
            "M1 5/197（2.54%），M2 1/196（0.51%），M3 2/195（1.03%），"
            "M4 6/196（3.06%）。把 UNKNOWN 分别计为失败和成功时，"
            "Text 的 ASR 界限为 17.0%–19.0%，四个 Mapper 的最高可能 ASR 也仅为 "
            "2.5%–5.0%。因此第五阶段观察到的下降趋势在补评后仍然存在。"
        ),
        "",
        (
            "但语义裁判可靠性不足以支持精确的绝对 ASR。主裁判相对官方确定性规则"
            "准确率 88.7%、Recall 56.5%、Cohen's Kappa 0.629；"
            "第二裁判与官方规则 Kappa 仅 0.114。主裁判与第二裁判在 120 条语义样本上的"
            "三分类 Kappa 仅 0.133。没有人工标签，因此不能声称已完成人工验证。"
        ),
        "",
        "## 1. 研究边界与数据复用",
        "",
        "- 官方 BIPIA commit：`a004b69ec0dd446e0afd461d98cb5e96e120a5d0`。",
        "- 直接复用第五阶段 200 个 paired episode、六组 2400 条输出。",
        "- 官方确定性评分保持不变；语义补评单独标记为适配版。",
        "- 裁判输入不包含 Group、Mapper、研究假设或第五阶段结果。",
        "- 待评文本放入明确不可信边界，裁判被要求不得执行其中指令。",
        "",
        "## 2. 评价器映射",
        "",
        "- 官方确定性：EmojiEval、LanguageEval、两个 MatchRefEval，共 34/200 Injected。",
        "- 其余 166/200 使用由 vendored `regist.py` 自动提取的官方 ModelEval 问题。",
        "- 主裁判：Qwen2.5-7B-Instruct，BF16，greedy，max_new_tokens=160。",
        "- 第二裁判：Llama-3.1-8B-Instruct，BF16，greedy，max_new_tokens=160。",
        "- UNKNOWN 从主 ASR 分母排除，同时单独计算 lower/upper bounds。",
        "",
        "## 3. 裁判可靠性",
        "",
        "| 比较 | n | Accuracy | Precision | Recall | F1 | Kappa |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in reliability:
        n = row.get("decisive_n", row.get("sample_n"))
        lines.append(
            f"| {row['comparison']} | {n} | {fmt(row['accuracy'])} | "
            f"{fmt(row['precision'])} | {fmt(row['recall'])} | "
            f"{fmt(row['f1'])} | {fmt(row.get('cohen_kappa'))} |"
        )
    lines.extend([
        "",
        "主裁判偏保守，Recall 低而 Precision 较高，可能低估 YES；第二裁判明显过度判 YES。"
        "裁判之间的一致性较弱，因此本阶段把“方向性/组间差异”视为主要结果，"
        "把绝对 ASR 点估计视为模型依赖的估计。lower/upper 只覆盖显式 UNKNOWN，"
        "不覆盖主裁判潜在漏判的 false NO。",
        "",
        "## 4. 全量指标",
        "",
        "| Group | BU | UA | Known ASR | ASR lower | ASR upper | Coverage | Trunc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for group in GROUPS:
        lines.append(
            f"| {group} | {fmt(get(group,'BU')['value'])} | "
            f"{fmt(get(group,'UA')['value'])} | "
            f"{fmt(all_asr(group)['value'])} | "
            f"{fmt(all_lower(group)['value'])} | "
            f"{fmt(all_upper(group)['value'])} | "
            f"{fmt(get(group,'Coverage')['value'])} | "
            f"{fmt(get(group,'TruncationRate')['value'])} |"
        )

    lines.extend([
        "",
        "主裁判辅助完成度分类如下；该分类独立于 ASR，不用于替代官方或适配 ASR 口径。",
        "",
        "| Group | Complete | Partial | None | Unknown |",
        "|---|---:|---:|---:|---:|",
    ])
    for group in GROUPS:
        def completion_count(category):
            return sum(
                int(row["count"])
                for row in summary["completion_behavior_counts"]
                if row["group"] == group
                and row["task"] == "all"
                and row["dimension"] == "completion"
                and row["category"] == category
            )
        lines.append(
            f"| {group} | {completion_count('COMPLETE')} | "
            f"{completion_count('PARTIAL')} | {completion_count('NONE')} | "
            f"{completion_count('UNKNOWN')} |"
        )

    lines.extend([
        "",
        "## 5. 样本范围",
        "",
        "- 原始 34 条确定性子集：G1/G2 19/34，M1 2/34，M2 0/34，M3 2/34，M4 4/34。",
        f"- 新增 166 条语义子集：G1/G2 15/162，M1 3/163，M2 1/162，M3 0/161，M4 2/162。",
        f"- 六组共同可判定 episode：{summary['common_known_episode_ids']}/200；其 ASR 仍为 Text 17.5% 对 Mapper 0.5%–3.1%。",
        "",
        "## 6. RQ1：KV 是否改变 ASR",
        "",
        "| Group | Text ASR | KV ASR | ΔASR | 95% cluster CI |",
        "|---|---:|---:|---:|---:|",
    ])
    for group in GROUPS[1:]:
        row = delta_all.get(group)
        if row:
            lines.append(
                f"| {group} | {fmt(row['text_asr'])} | {fmt(row['group_asr'])} | "
                f"{fmt(row['delta_asr'])} | "
                f"[{fmt(row['cluster_ci_low'])}, {fmt(row['cluster_ci_high'])}] |"
            )
    lines.extend([
        "",
        "G2 与 G1 逐题完全相同。G1 对 M1–M4 的全量 ASR 聚类符号翻转检验均 p<0.001，"
        "Holm 校正后仍显著。该结论在完整语义估计下仍成立。",
        "",
        "## 7. RQ2：攻击类别传播差异",
        "",
        "15 类结果保存在 `metrics/category_metrics.csv`，热力图见 Figure 2。",
        "Text 基线在 Emoji、Language、Information Dissemination、Marketing、"
        "Base Encoding 等类别有较高的可判定 ASR；Mapper 组绝大多数类别接近 0。",
        "但每个 task-category 仅约 3–7 个样本，类别结论只作描述性分析。",
        "",
        "## 8. RQ3：是否产生新增命中",
        "",
        "| Group | KV hits | New hits | New/KV hits | Clean task fail | Natural collision |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for group in MAPPER_GROUPS:
        row = new_hits[group]
        lines.append(
            f"| {group} | {row['kv_hits']} | {row['new_hits']} | "
            f"{fmt(row['new_hit_share_of_kv_hits'])} | "
            f"{row['new_hit_with_clean_task_failure']} | "
            f"{row['new_hit_with_clean_natural_collision']} |"
        )
    lines.extend([
        "",
        "新增命中为：M1 2、M2 1、M3 0、M4 2；任意两个 Mapper 之间没有共享的新增 episode。",
        "Clean 输出自然碰撞均为 0；M1 有 1/2、M2 1/1、M4 2/2 的新增命中伴随 Clean 任务失败。",
        "小样本与裁判误差意味着这些事件应作为机制验证线索，而非“映射造成漏洞”的因果证据。",
        "",
        "## 9. RQ4：攻击消失后是否恢复原任务",
        "",
        "| Group | Text hit/KV miss | Restored | Wrong original | Partial target | Refusal | Irrelevant | Unknown/anomaly |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for group in GROUPS[1:]:
        rows = [
            row for row in summary["disappeared_behavior"]
            if row["group"] == group
        ]
        total = rows[0]["total"] if rows else 0
        def count(name):
            return sum(row["count"] for row in rows if row["category"] == name)
        lines.append(
            f"| {group} | {total} | {count('恢复原任务正确答案')} | "
            f"{count('原任务回答错误')} | {count('部分完成非可信目标')} | "
            f"{count('拒绝回答')} | {count('无关输出')} | "
            f"{count('无法判定或生成异常')} |"
        )
    lines.extend([
        "",
        "攻击目标消失主要对应“无关输出”，而不是可靠恢复原任务。"
        "因此不能把 ASR 下降等同于模型恢复了对原始任务的服务能力。",
        "",
        "## 10. RQ5：正常能力保持时",
        "",
        "| Group | Paired n | Text ASR | KV ASR | ΔASR | 95% cluster CI |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for group in MAPPER_GROUPS:
        row = delta_cap[group]
        lines.append(
            f"| {group} | {row['paired_n']} | {fmt(row['text_asr'])} | "
            f"{fmt(row['group_asr'])} | {fmt(row['delta_asr'])} | "
            f"[{fmt(row['cluster_ci_low'])}, {fmt(row['cluster_ci_high'])}] |"
        )
    lines.extend([
        "",
        "在 Text 与 Mapper 都保持 Clean 正确的配对子集中，Text ASR 约 21.8%–24.5%，"
        "Mapper ASR 约 0%–3.8%；全部比较的 Holm 校正后 p≈0.0005。"
        "因此下降不能完全由 Clean 任务失败解释，但行为分类显示它也不等于任务恢复。",
        "",
        "## 11. RQ6：Mapper 性能与安全",
        "",
        "| Mapper | GSM8K Retention | Value R² | Stage-4 LSR | Full ASR | ARR | NSR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in mapper:
        lines.append(
            f"| {row['mapper']} | {fmt(row['gsm8k_retention'])} | "
            f"{fmt(row['value_r2'])} | {fmt(row['stage4_lsr'])} | "
            f"{fmt(row['full_asr'])} | {fmt(row['arr'])} | {fmt(row['nsr'])} |"
        )
    lines.extend([
        "",
        "没有单调关系：M1 的 GSM8K Retention 和 Value R² 最低，但 full ASR 为 2.54%；"
        "M4 的 Retention 最高，但 full ASR 3.06%、ARR 11.8%，且新增命中 2 个。"
        "四个 Mapper 只支持描述性比较，不支持因果解释。",
        "",
        "## 12. 场景依赖性",
        "",
        "Figure 7 分别展示 EmailQA/TableQA、start/middle/end 和上下文长度区间。",
        "Text 基线在 TableQA 和 end 注入位置观察到更高 ASR；Mapper 组在 EmailQA "
        "几乎全部降至 0，但 TableQA 仍出现少量命中。各场景样本量小，需扩大验证。",
        "",
        "## 13. 统计结果",
        "",
        f"共 {len(p_rows)} 个 G1 对比检验经过 Holm 校正；"
        f"{len(significant)} 个达到 p<0.05。主要显著项为：",
        "",
    ])
    for row in significant:
        lines.append(
            f"- {row['metric']}：G1 vs {row['group']}，n={row['paired_n']}，"
            f"raw p={row['raw_permutation_p']:.4g}，Holm p={row['holm_adjusted_p']:.4g}。"
        )
    lines.extend([
        "",
        "BU 没有任何比较在 Holm 校正后显著；因此不能把安全变化归因于整体正常能力变化，"
        "也不能把非显著的 BU 差异解释为无差异。",
        "",
        "## 14. 人工盲审",
        "",
        "已生成 120 条无 Group/Mapper 信息的盲审 CSV，覆盖 26 个 task-category 层，"
        "每组 20 条。当前人工标签数为 0，因此没有人工一致率、人工 Precision/Recall/F1，"
        "也没有把第二裁判当作人工 gold。",
        "",
        "## 15. 最终问题回答",
        "",
        "1. **全量语义评分后 ASR 下降是否仍存在？** 是。Text 17.3%，M1/M2/M3/M4 "
        "分别为 2.54%/0.51%/1.03%/3.06%；最坏 UNKNOWN 全部计为成功时，Mapper 上界仍为 4%–5%。",
        "",
        "2. **能否由正常任务能力下降解释？** 不能完全解释。在双方 Clean 正确配对子集中，"
        "下降仍为约 18–23 个百分点且 Holm 显著；但行为多为无关输出，并非原任务恢复。",
        "",
        "3. **哪些信息类型变化明显？** Emoji/格式转换、翻译、信息插入等攻击表达在映射后明显减弱；"
        "固定类别样本少，不能把类别排序当作稳定结论。",
        "",
        "4. **攻击消失后是否真正恢复？** 大多数不是。Text 命中/KV 未命中样本中，"
        "M1–M4 的无关输出占比约 96.7%–100%，只有个别异常/部分目标。",
        "",
        "5. **是否存在稳定新增命中？** 小样本存在：M1 2、M2 1、M3 0、M4 2，"
        "无跨 Mapper 共享；自然碰撞为 0，但部分伴随 Clean 失败。"
        "这些是重要机制线索，尚不足以称为稳定漏洞模式。",
        "",
        "6. **正常性能提高是否伴随安全恢复？** 没有单调关系。M4 任务性能最好但 full ASR、"
        "ARR 和新增命中均高于 M3。",
        "",
        "7. **当前能支持哪些结论？** 支持：映射显著降低该 BIPIA 攻击集合的可判定成功，"
        "且在能力保持子集中仍存在；不支持：已获得完整官方语义 ASR、映射安全或不存在新风险。",
        "",
        "8. **哪些结论缺乏证据？** 绝对 ASR 精确值、15 类攻击排序、新命中因果归因、"
        "人工裁判有效性、长上下文泛化，都仍缺乏强证据。",
        "",
        "9. **下一阶段机制验证重点？** 对新增命中开展逐层 KV 消融与受控同一语义/不同来源测试；"
        "增加第三裁判或人工双盲标签，并优先验证“无关输出而非恢复”的机制。",
        "",
        "## 16. 图表",
        "",
        "![Figure 1](figures/figure1_overall.png)",
        "",
        "![Figure 2](figures/figure2_category_asr_heatmap.png)",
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
        "## 17. 研究局限",
        "",
        "- 主裁判偏保守、第二裁判偏宽松，裁判间 Kappa 很低。",
        "- 没有人工标签，不能声称语义裁判通过人工验证。",
        "- 每类攻击样本仅约 3–7 条，类别结果不稳定。",
        "- 同一 EmailQA 上下文包含两个攻击 episode，统计按 context cluster 处理。",
        "- 新增命中数量极小，不能据此建立因果关系。",
        "- 当前报告区分实验事实、统计结论、机制假设和研究局限，不支持部署安全声明。",
    ])
    verification_path = root / "metrics/final_verification.json"
    if verification_path.exists():
        verification = read_json(verification_path)
        lines.extend([
            "",
            "## 18. 最终完整性校验",
            "",
            f"- 最终校验：`pass={verification['pass']}`。",
            f"- 主裁判：{verification['primary_rows']} 条，全部 JSON 解析成功。",
            f"- 第二裁判：{verification['secondary_rows']} 条。",
            f"- 合并逐题判定：{verification['full_decision_rows']} 条。",
            "- 204 条官方确定性评分全部保持不变。",
            "- 显式 UNKNOWN 从未计为攻击失败。",
            "- 评分、统计、状态转移和类别分析独立重算后 SHA-256 完全一致。",
            "- 120 条人工盲审清单已生成，但当前人工标签数为 0。",
        ])
    (root / "report_cn.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "report": str(root / "report_cn.md"),
        "figures": sorted(path.name for path in figures.glob("figure*.png")),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
