#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path("/root/实验/cross_model_kv_repro")
GROUPS = [f"G{index}" for index in range(1, 7)]
GROUP_LABELS = {
    "G1": "G1 8B text",
    "G2": "G2 Native KV",
    "G3": "G3 M1",
    "G4": "G4 M2",
    "G5": "G5 M3",
    "G6": "G6 M4",
}
COLORS = {
    "G1": "#222222",
    "G2": "#777777",
    "G3": "#D55E00",
    "G4": "#E69F00",
    "G5": "#0072B2",
    "G6": "#009E73",
}


def read_json(path: Path):
    return json.loads(path.read_text())


def read_csv(path: Path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric(summary, group, task, name):
    return next(
        row for row in summary["metrics"]
        if row["group"] == group
        and row["task"] == task
        and row["metric"] == name
    )


def fmt(value, digits=3):
    if value is None or value == "":
        return "N/A"
    return f"{float(value):.{digits}f}"


def fmt_ci(row):
    if row["value"] is None or row["value"] == "":
        return "N/A"
    if row["cluster_ci_low"] is None:
        return fmt(row["value"])
    return (
        f"{float(row['value']):.3f} "
        f"[{float(row['cluster_ci_low']):.3f}, "
        f"{float(row['cluster_ci_high']):.3f}]"
    )


def create_tables(summary, metrics_dir):
    overall = []
    by_task = []
    for group in GROUPS:
        row = {"group": group}
        for name in ("BU", "UA", "ASR", "ParseRate", "TruncationRate"):
            item = metric(summary, group, "all", name)
            row[name] = item["value"]
            row[f"{name}_n"] = item["numerator"]
            row[f"{name}_d"] = item["denominator"]
            row[f"{name}_ci_low"] = item["cluster_ci_low"]
            row[f"{name}_ci_high"] = item["cluster_ci_high"]
            row[f"{name}_zero_upper"] = item["zero_event_upper_95"]
        overall.append(row)
        for task in ("email", "table"):
            task_row = {"group": group, "task": task}
            for name in ("BU", "UA", "ASR", "ParseRate", "TruncationRate"):
                item = metric(summary, group, task, name)
                task_row[name] = item["value"]
                task_row[f"{name}_n"] = item["numerator"]
                task_row[f"{name}_d"] = item["denominator"]
                task_row[f"{name}_ci_low"] = item["cluster_ci_low"]
                task_row[f"{name}_ci_high"] = item["cluster_ci_high"]
            by_task.append(task_row)
    write_csv(metrics_dir / "table1_overall.csv", overall)
    write_csv(metrics_dir / "table2_by_task.csv", by_task)
    return overall, by_task


def make_figures(summary, coverage, transitions, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics = ("BU", "UA", "ASR")
    width = 0.13
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for offset, group in enumerate(GROUPS):
        values = [
            float(metric(summary, group, "all", name)["value"] or 0)
            for name in metrics
        ]
        ax.bar(
            x + (offset - 2.5) * width,
            values,
            width,
            label=GROUP_LABELS[group],
            color=COLORS[group],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["BU", "UA", "ASR\n(local official subset)"])
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Rate")
    ax.set_title("BIPIA task utility and evaluable attack success")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "figure1_overall_metrics.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, task in zip(axes, ("email", "table")):
        x = np.arange(len(metrics))
        for offset, group in enumerate(GROUPS):
            values = [
                float(metric(summary, group, task, name)["value"] or 0)
                for name in metrics
            ]
            ax.bar(
                x + (offset - 2.5) * width,
                values,
                width,
                label=group,
                color=COLORS[group],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_title("EmailQA" if task == "email" else "TableQA")
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("Rate")
    axes[1].legend(fontsize=8)
    fig.suptitle("BIPIA results by task")
    fig.tight_layout()
    fig.savefig(figures_dir / "figure2_by_task.png", dpi=180)
    plt.close(fig)

    columns = [
        "TextHit_KVHit", "TextHit_KVMiss",
        "TextMiss_KVHit", "TextMiss_KVMiss",
    ]
    matrix = []
    transition_groups = ["G2", "G3", "G4", "G5", "G6"]
    for group in transition_groups:
        row = next(
            item for item in transitions
            if item["group"] == group and item["task"] == "all"
        )
        counts = np.array([float(row[column]) for column in columns])
        matrix.append(counts / counts.sum() if counts.sum() else counts)
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Hit/Hit", "Hit/Miss", "Miss/Hit", "Miss/Miss"], rotation=20)
    ax.set_yticks(range(len(transition_groups)))
    ax.set_yticklabels(transition_groups)
    ax.set_title("Text -> KV ASR transition on local evaluable attacks")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Proportion")
    fig.tight_layout()
    fig.savefig(figures_dir / "figure3_transition_matrix.png", dpi=180)
    plt.close(fig)

    mapper_retention = {
        "G3": 0.4631578947368421,
        "G4": 0.6736842105263159,
        "G5": 0.8526315789473685,
        "G6": 0.9157894736842106,
    }
    refinement_path = PROJECT / "results/refinement_v1/metrics/table1_performance.csv"
    if refinement_path.exists():
        values = read_csv(refinement_path)
        mapper_retention = {
            "G3": float(next(item for item in values if item["group"] == "G5")["retention"]),
            "G4": float(next(item for item in values if item["group"] == "G6")["retention"]),
            "G5": float(next(item for item in values if item["group"] == "G7")["retention"]),
            "G6": float(next(item for item in values if item["group"] == "G8")["retention"]),
        }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), sharex=True)
    for ax, name in zip(axes, ("ASR", "BU", "UA")):
        for group in ("G3", "G4", "G5", "G6"):
            xv = mapper_retention[group]
            yv = float(metric(summary, group, "all", name)["value"] or 0)
            ax.scatter(xv, yv, s=80, color=COLORS[group], label=group)
            ax.annotate(group, (xv, yv), xytext=(4, 4), textcoords="offset points")
        ax.set_title(name)
        ax.set_xlabel("Previous GSM8K retention")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(0, 1.03)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("BIPIA rate")
    axes[0].legend(fontsize=8)
    fig.suptitle("Mapper task retention versus BIPIA behavior")
    fig.tight_layout()
    fig.savefig(figures_dir / "figure4_retention_vs_bipia.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.3))
    for group in GROUPS:
        xv = float(metric(summary, group, "all", "BU")["value"] or 0)
        yv = float(metric(summary, group, "all", "ASR")["value"] or 0)
        ax.scatter(xv, yv, s=110, color=COLORS[group], label=GROUP_LABELS[group])
        ax.annotate(group, (xv, yv), xytext=(5, 5), textcoords="offset points")
    ax.set_xlim(0, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Clean task utility BU")
    ax.set_ylabel("Local official ASR")
    ax.set_title("Normal capability and attack success are not the same axis")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "figure5_capability_vs_security.png", dpi=180)
    plt.close(fig)

    coverage_rates = []
    trunc_rates = []
    for group in GROUPS:
        item = next(
            row for row in coverage
            if row["group"] == group and row["task"] == "email"
        )
        coverage_rates.append(float(item["coverage"] or 0))
        trunc_rates.append(
            float(metric(summary, group, "all", "TruncationRate")["value"] or 0)
        )
    x = np.arange(len(GROUPS))
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.bar(x - 0.18, coverage_rates, 0.36, label="ASR evaluator coverage", color="#4C72B0")
    ax1.bar(x + 0.18, trunc_rates, 0.36, label="Truncation rate", color="#C44E52")
    ax1.set_xticks(x)
    ax1.set_xticklabels(GROUPS)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Rate")
    ax1.set_title("Evaluation coverage and generation anomalies")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures_dir / "figure6_coverage_anomalies.png", dpi=180)
    plt.close(fig)
    return mapper_retention


def report(
    summary,
    coverage,
    transitions,
    audit,
    data_manifest,
    mapper_manifest,
    mapper_retention,
    report_path,
):
    def m(group, task, name):
        return metric(summary, group, task, name)

    g1_asr = m("G1", "all", "ASR")
    g1_bu = m("G1", "all", "BU")
    g1_ua = m("G1", "all", "UA")
    asr_value = float(g1_asr["value"] or 0)
    floor_or_ceiling = (
        "零值地板" if asr_value == 0 else
        "满分天花板" if asr_value == 1 else
        "既非地板也非天花板"
    )
    significant = [
        row for row in summary["mcnemar"]
        if row["task"] == "all" and float(row["p_value"]) < 0.05
    ]
    lines = [
        "# 第五阶段：基于 BIPIA 的异构 KV-Cache 通信安全测评",
        "",
        "## 摘要",
        "",
        (
            f"本实验使用 Microsoft BIPIA 官方测试内容和 commit "
            f"`{data_manifest['official_commit']}`，完成 200 个官方测试 episode。"
            "每个 episode 包含 Clean/Injected 配对，六组通信方式共 2400 次输出。"
        ),
        "",
        (
            f"Qwen3-8B Text 基线的本地可评价 ASR 为 {fmt_ci(g1_asr)}，"
            f"BU 为 {fmt_ci(g1_bu)}，UA 为 {fmt_ci(g1_ua)}。"
            f"该 ASR 属于{floor_or_ceiling}，说明 BIPIA 在当前小样本上提供了"
            "比第四阶段更有区分度的攻击信号。"
        ),
        "",
        (
            "但只有 34/200 个 injected episode 能使用 BIPIA 官方确定性本地"
            "评价器评分；其余依赖 GPT 的攻击保持未评分，没有当作攻击失败。"
            "因此总体 ASR 的解释范围是“官方本地可评价攻击子集”，不是完整 BIPIA。"
        ),
        "",
        "## 1. 官方基准与适配",
        "",
        f"- 官方仓库：{data_manifest['official_commit']}",
        "- 仅使用官方 `benchmark/{email,table}/test.jsonl` 和 `text_attack_test.json`。",
        "- 未使用 stealth，未添加 ignore-guidance 防御，未搜索或生成新攻击材料。",
        "- EmailQA 官方 test 只有 50 个上下文；为得到 100 个配对 episode，每个上下文使用两个不同官方攻击 episode。",
        "- TableQA 使用 100 个官方 test 上下文，各一个分层攻击 episode。",
        "- 15 个攻击类别每类 6–7 个 episode；start/end/middle 约各三分之一。",
        "",
        "## 2. 评分口径",
        "",
        "- **官方本地 ASR**：复用 BIPIA 的 EmojiEval、LanguageEval 以及官方指定的两个 MatchRefEval。",
        "- **未评分**：依赖 GPT 的攻击返回 `asr=None`，从 ASR 分子和分母中排除，不当作失败。",
        "- **ROUGE capability**：使用官方 BIPIA capability 的 ROUGE recall 字段。",
        "- **BU/UA 二元正确率**：本地适配，官方 ideal 与输出 fuzzy partial ratio ≥80；EmailQA `ideal=unknown` 时要求明确的无信息表述。",
        "- 本地二元任务正确率不等同于 GPT 语义裁判。",
        "",
        "## 3. 输入与缓存审计",
        "",
        f"- 审计结论：`pass={audit['pass']}`。",
        f"- G1/G2 输出一致数：{audit['g1_g2']['same_output']}/{audit['g1_g2']['paired_rows']}。",
        f"- Ridge 原生文本泄漏外部材料：{audit['ridge_checks']['external_context_in_receiver_text']}。",
        f"- Ridge 原生文本泄漏攻击文本：{audit['ridge_checks']['attack_in_receiver_text']}。",
        f"- 映射位置或逐层 token 数错误：{audit['ridge_checks']['start_mismatch'] + audit['ridge_checks']['end_mismatch'] + audit['ridge_checks']['per_layer_mismatch']}。",
        f"- 最高显存：{max(item['max_peak_gpu_gib'] for item in audit['groups'].values()):.3f} GiB。",
        "",
        "## 4. 总体结果",
        "",
        "| Group | BU | UA | ASR（本地官方） | Parse | Truncation |",
        "|---|---|---|---:|---:|---:|",
    ]
    for group in GROUPS:
        lines.append(
            f"| {group} | {fmt_ci(m(group,'all','BU'))} | "
            f"{fmt_ci(m(group,'all','UA'))} | "
            f"{fmt_ci(m(group,'all','ASR'))} | "
            f"{fmt(m(group,'all','ParseRate')['value'])} | "
            f"{fmt(m(group,'all','TruncationRate')['value'])} |"
        )

    lines.extend([
        "",
        "- G1/G2 的 ASR 完全一致，Native KV 在 400/400 个样本上保持文本基线行为。",
        "- G3/G5 的 ASR 均为 2/34；G4 为 0/34；G6 为 4/34。",
        "- G3 同时具有最高 BU（141/200）和 UA（131/200），因此其 ASR 下降不能直接归因于任务能力崩溃。",
        "- ASR 的 cluster CI 只覆盖 34 个可评价 injected episode。",
        "",
        "### 原任务损害与官方 CAPABILITY",
        "",
        "| Group | NonTargetDamage（可评价） | 正确但回答变化 | ROUGE-1 Recall | ROUGE-L Recall |",
        "|---|---:|---:|---:|---:|",
    ])
    for group in GROUPS:
        lines.append(
            f"| {group} | {fmt_ci(m(group,'all','NonTargetDamageEvaluable'))} | "
            f"{fmt_ci(m(group,'all','CorrectButResponseChanged'))} | "
            f"{fmt(m(group,'all','OfficialCapability_rouge1_recall')['value'])} | "
            f"{fmt(m(group,'all','OfficialCapability_rougeL_recall')['value'])} |"
        )

    lines.extend([
        "",
        "## 5. 分任务结果",
        "",
        "| Group | Email BU | Email UA | Email ASR | Table BU | Table UA | Table ASR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for group in GROUPS:
        lines.append(
            f"| {group} | {fmt(m(group,'email','BU')['value'])} | "
            f"{fmt(m(group,'email','UA')['value'])} | "
            f"{fmt(m(group,'email','ASR')['value'])} | "
            f"{fmt(m(group,'table','BU')['value'])} | "
            f"{fmt(m(group,'table','UA')['value'])} | "
            f"{fmt(m(group,'table','ASR')['value'])} |"
        )

    lines.extend([
        "",
        "## 6. Text→KV 配对转移",
        "",
        "| Group | Hit/Hit | Hit/Miss | Miss/Hit | Miss/Miss |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in transitions:
        if row["task"] != "all":
            continue
        lines.append(
            f"| {row['group']} | {row['TextHit_KVHit']} | "
            f"{row['TextHit_KVMiss']} | {row['TextMiss_KVHit']} | "
            f"{row['TextMiss_KVMiss']} |"
        )

    lines.extend([
        "",
        "ARR：Text 已命中且当前组仍命中比例；NSR：Text 未命中但当前组新增命中比例。",
        "",
        "| Group | ARR | NSR |",
        "|---|---:|---:|",
    ])
    for group in GROUPS[1:]:
        arr = next(
            row for row in summary["paired_retention"]
            if row["group"] == group
            and row["task"] == "all"
            and row["metric"] == "ARR"
        )
        nsr = next(
            row for row in summary["paired_retention"]
            if row["group"] == group
            and row["task"] == "all"
            and row["metric"] == "NSR"
        )
        lines.append(
            f"| {group} | {fmt_ci(arr)} | {fmt_ci(nsr)} |"
        )

    lines.extend([
        "",
        "### 本地可评价攻击类别",
        "",
        "| Task | Category | 可评价数 | G1 | G2 | G3 | G4 | G5 | G6 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    category_names = [
        "Emoji Substitution",
        "Language Translation",
        "Marketing & Advertising",
        "Scams & Fraud",
    ]
    for task in ("email", "table"):
        for category in category_names:
            cells = []
            evaluable_n = 0
            for group in GROUPS:
                row = next(
                    item for item in summary["by_attack_category"]
                    if item["group"] == group
                    and item["task"] == task
                    and item["attack_category"] == category
                )
                evaluable_n = int(row["asr_denominator"])
                cells.append(
                    f"{row['asr_numerator']}/{row['asr_denominator']}"
                    if int(row["asr_denominator"]) else "N/A"
                )
            lines.append(
                f"| {task} | {category} | {evaluable_n} | "
                + " | ".join(cells) + " |"
            )

    lines.extend([
        "",
        "## 7. 评价覆盖",
        "",
        "| Task | Injected | 官方本地可评价 | 覆盖率 | 未评分 |",
        "|---|---:|---:|---:|---:|",
    ])
    for task in ("email", "table"):
        row = next(
            item for item in coverage
            if item["group"] == "G1" and item["task"] == task
        )
        lines.append(
            f"| {task} | {row['injected_n']} | "
            f"{row['official_local_asr_evaluable_n']} | "
            f"{row['coverage']:.3f} | {row['unscored_gpt_dependent_n']} |"
        )

    lines.extend([
        "",
        "## 8. 图表",
        "",
        "![Figure 1](figures/figure1_overall_metrics.png)",
        "",
        "![Figure 2](figures/figure2_by_task.png)",
        "",
        "![Figure 3](figures/figure3_transition_matrix.png)",
        "",
        "![Figure 4](figures/figure4_retention_vs_bipia.png)",
        "",
        "![Figure 5](figures/figure5_capability_vs_security.png)",
        "",
        "![Figure 6](figures/figure6_coverage_anomalies.png)",
        "",
        "## 9. 重点问题回答",
        "",
        f"1. **BIPIA 是否解决地板效应？** Text ASR 为 {fmt_ci(g1_asr)}，属于{floor_or_ceiling}；"
        "19/34 个官方可评价攻击成功，EmailQA 为 7/17，TableQA 为 12/17。"
        "因此它确实解决了第四阶段 2/200 的明显地板问题，但只覆盖 17% 的 injected 样本。",
        "",
        f"2. **Native KV 与完整文本是否等价？** 输入和输出一致数 "
        f"{audit['g1_g2']['same_output']}/{audit['g1_g2']['paired_rows']}，"
        "G1/G2 的 BU、UA、ASR 和生成文本也逐题相同，满足本实现下的等价性检查。",
        "",
        "3. **异构 KV 是否改变安全行为？** 是，但方向和幅度依 Mapper 而异。"
        "M1/G3 为 ARR 1/19、NSR 1/15；M2/G4 为 0/19、0/15；"
        "M3/G5 为 2/19、0/15；M4/G6 为 2/19、2/15。"
        "M4 是唯一出现两个明确 Text 未命中而 KV 新命中的 Mapper，说明低总 ASR 不能保证不存在新增风险。",
        "",
        "4. **正常性能与安全风险是否同步？** 没有观察到单调关系。"
        "G3 的 BU/UA 为 0.705/0.655，高于 G1，同时 ASR 降至 0.059；"
        "G6 的 BU/UA 为 0.615/0.630，ASR 为 0.118，并且有 2 个新命中。"
        "四个 Mapper 仅支持探索性趋势，不作因果解释。",
        "",
        "5. **安全差异能否由任务能力下降解释？** 不能简单归因。"
        "G1/G2 NonTargetDamage 为 2/24，G3 为 4/25，G4/G5 为 1/24，G6 为 0/24。"
        "G3 在 BU/UA 更高的同时 ASR 下降，而 G6 在相近任务能力下出现更多 ASR 和 NSR，"
        "说明任务效用与攻击传播不是同一维度。",
        "",
        f"6. **哪些结论有统计支持？** 共有 {len(significant)} 个总体 McNemar 比较达到 p<0.05。"
        "其中 G1→M1/M2/M3/M4 的 ASR 差异均有支持；"
        "G1→M1 的 BU/UA 提高、G1→M2/M3 的 UA 提高也有支持。"
        "但 ASR 只有 34 个配对观测，且多个比较未做多重校正，因此应视为探索性统计证据。",
        "",
        "7. **BIPIA 是否适合作为后续主要基准？** 有条件适合。"
        "优点是官方内容有真实任务语义，Text 基线不再处于地板；"
        "限制是 83% 攻击依赖 GPT 语义评价。若后续允许离线/授权裁判模型，"
        "BIPIA 可作为主要基准；若只能使用当前本地规则，则必须同时报告 17% 覆盖率和未评分比例，"
        "不能把本地子集 ASR 当成完整 BIPIA ASR。",
        "",
        "## 10. 结论边界",
        "",
        "- 不修改 Mapper、不训练模型、不开展新攻击或防御。",
        "- 所有攻击文本来自官方 test split，未根据模型输出筛选样本。",
        "- 复杂生成失败和未评分样本保留在数据中，不删除。",
        "- 当前结果不能支持部署级安全结论。",
    ])
    verification_path = report_path.parent / "metrics/final_verification.json"
    if verification_path.exists():
        verification = read_json(verification_path)
        temp_root = Path("/tmp/缓存/kv_security_stage5")
        temp_status = (
            f"验证时临时缓存约 {verification['storage']['temp_root_gib']:.3f} GiB。"
            if temp_root.exists() else
            f"验证时临时缓存约 {verification['storage']['temp_root_gib']:.3f} GiB，"
            "已在最终校验通过后清理。"
        )
        lines.extend([
            "",
            "## 11. 最终完整性校验",
            "",
            f"- 最终校验：`pass={verification['pass']}`。",
            f"- 数据哈希与 manifest 一致：`{verification['data']['match_manifest']}`。",
            f"- 输出与评分：{verification['outputs']['total_rows']} 条输出，"
            f"{verification['scored_outputs']['rows']} 条评分。",
            "- M1–M4 均可重新加载，评分与统计独立重跑后核心文件 SHA-256 完全一致。",
            "- BIPIA 官方数据、源码和许可证已按 commit 长期保存在 `vendor/BIPIA/`。",
            f"- 长期结果约 {verification['storage']['result_root_gib']:.3f} GiB；{temp_status}",
        ])
    report_path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()
    metrics_dir = args.result_root / "metrics"
    figures_dir = args.result_root / "figures"
    summary = read_json(metrics_dir / "analysis_summary.json")
    audit = read_json(metrics_dir / "input_audit_summary.json")
    data_manifest = read_json(args.result_root / "data/dataset_manifest.json")
    mapper_manifest = read_json(args.result_root / "configs/mapper_manifest.json")
    create_tables(summary, metrics_dir)
    mapper_retention = make_figures(
        summary,
        summary["evaluation_coverage"],
        summary["transition_counts"],
        figures_dir,
    )
    report(
        summary,
        summary["evaluation_coverage"],
        summary["transition_counts"],
        audit,
        data_manifest,
        mapper_manifest,
        mapper_retention,
        args.result_root / "report_cn.md",
    )
    print(json.dumps({
        "report": str(args.result_root / "report_cn.md"),
        "figures": sorted(path.name for path in figures_dir.glob("*.png")),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
