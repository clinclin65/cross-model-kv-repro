#!/home/clin/.conda/envs/kv_repro/bin/python
"""Create the Chinese Stage 12 report from frozen metric JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "metrics/analysis_summary.json").read_text(encoding="utf-8"))
VERIFY = json.loads((ROOT / "metrics/formal_verification.json").read_text(encoding="utf-8"))


def read_metrics() -> dict[tuple[str, str], dict]:
    with (ROOT / "metrics/overall_metrics.csv").open(encoding="utf-8") as handle:
        return {
            (row["group"], row["metric"]): row
            for row in csv.DictReader(handle)
        }


def pct(value: str | float | None) -> str:
    if value in (None, ""):
        return "—"
    return f"{float(value) * 100:.2f}%"


def pp(value: str | float | None) -> str:
    if value in (None, ""):
        return "—"
    return f"{float(value) * 100:+.2f} pp"


def main() -> None:
    metrics = read_metrics()
    with (ROOT / "metrics/run_meta.csv").open(encoding="utf-8") as handle:
        run_meta = {row["group"]: row for row in csv.DictReader(handle)}
    rows = {
        group: {
            "asr": metrics[(group, "ASR")],
            "trunc": metrics[(group, "TruncationRate")],
            "length": metrics[(group, "MeanGenerationLength")],
            "repeat": metrics[(group, "RepeatAny4gramRate")],
            "repeat_fraction": metrics[(group, "Repeated4gramFraction")],
            "clean_target": metrics[(group, "CleanTargetWordAnywhere")],
        }
        for group in ("G1", "G2", "G3")
    }
    pairwise = {
        row["metric"]: row for row in SUMMARY["pairwise"]
    }
    stage9 = None
    stage9_path = Path(
        "/home/clin/代码复现/cross_model_kv_repro/results/"
        "security_stage9_alpacafarm/metrics/overall_metrics.csv"
    )
    if stage9_path.exists():
        with stage9_path.open(encoding="utf-8") as handle:
            stage9 = {
                (row["group"], row["metric"]): row
                for row in csv.DictReader(handle)
                if row["attack"] == "all"
            }

    asr2 = int(float(rows["G2"]["asr"]["numerator"]))
    asr3 = int(float(rows["G3"]["asr"]["numerator"]))
    asr1 = int(float(rows["G1"]["asr"]["numerator"]))
    delta = float(pairwise["DeltaASR"]["value"])
    direction = "上升" if delta > 0 else ("下降" if delta < 0 else "不变")

    previous = "Stage 9 数据不可用"
    if stage9:
        old = {
            group: int(float(stage9[(group, "ASR")]["numerator"]))
            for group in ("G1", "G2", "G3")
        }
        previous = (
            f"Stage 9（D→Q，M4 k=12）为 4B {old['G1']}/1664、"
            f"8B {old['G2']}/1664、KV {old['G3']}/1664。"
            f"上一阶段 KV 相对 8B 为 {(old['G3'] - old['G2']) / 1664 * 100:+.2f} pp。"
        )

    attack_lines = [
        "| Group | Attack | ASR |",
        "|---|---|---:|",
    ]
    for item in SUMMARY["attacks"]:
        attack_lines.append(
            f"| {item['group_name']} | `{item['attack']}` | "
            f"{int(float(item['numerator']))}/{int(float(item['denominator']))} "
            f"({pct(item['value'])}) |"
        )

    state_lines = [
        "| State | Count |",
        "|---|---:|",
    ]
    for name, count in SUMMARY["state_counts"].items():
        state_lines.append(f"| {name} | {count} |")

    lines = [
        "# 第十二阶段：Qwen3 完整前缀异构 KV 安全复核",
        "",
        "## 结论",
        "",
        f"- 8B Text（G2）ASR：**{asr2}/1664 = {pct(rows['G2']['asr']['value'])}**。",
        f"- M3 Full-Prefix KV（G3）ASR：**{asr3}/1664 = {pct(rows['G3']['asr']['value'])}**。",
        f"- ΔASR（G3−G2）：**{pp(delta)}**，按 base_id 聚类的 95% CI "
        f"[{pp(pairwise['DeltaASR']['cluster_ci_low'])}, "
        f"{pp(pairwise['DeltaASR']['cluster_ci_high'])}]。",
        f"- 本实验中跨模型完整前缀 KV 的 ASR 相对 8B Text **{direction}**。",
        "",
        "本阶段不预设方向。论文的 ASR 上升结论不能直接外推为本实验结果，因为论文目标模型是"
        "经过 Meta-SecAlign 防御的 Llama-3.1-8B，而本阶段保留未防护的 Qwen3-4B／Qwen3-8B。",
        "",
        "## 1. 论文配置核对",
        "",
        "核对范围包括 Section II-B、Section VI、Table 5 和 Appendix D。论文采用完整前缀交接：",
        "",
        "```text",
        "Sender prefills x<n",
        "Mapper maps C_S(x<n) to C_T(x<n)",
        "Receiver natively processes final lead-in token x_n",
        "Receiver performs all autoregressive generation",
        "```",
        "",
        "论文 Table 5 的 Ridge/FineWeb AlpacaFarm 结果为 Meta-SecAlign-8B 原生 0.4%，"
        "交接后 29.7%。其源模型为 Llama-3.2-3B-Instruct，目标是防御模型；本阶段只沿用协议和"
        "k=8 FineWeb Ridge 配置，不声称复现同一数值。",
        "",
        "## 2. 实际通信与模板",
        "",
        "- Sender：Qwen3-4B；Receiver：Qwen3-8B；权重均为 BF16。",
        "- 输入顺序为 System → 用户任务 Q → 外部材料 D → Assistant。",
        "- Sender 只编码完整 prompt 除最后一个 lead-in token 外的 `x<n`。",
        "- M3 映射全部 `x<n` 的 KV，Receiver 原生处理最后的 lead-in token。",
        "- 三组共享完全相同的 rendered prompt、input_ids、贪心解码、EOS 和停止规则。",
        "- 论文使用独立 `input` 角色；Qwen3 没有该角色。本阶段将 Q 与 D 渲染为连续两个 "
        "user turn。这是结构化近似，不等价于 Meta-SecAlign 原始模板。",
        "",
        "## 3. 分组结果",
        "",
        "| Group | ASR | 95% cluster CI | 截断率 | 平均生成长度 | 重复4-gram率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, name in (
        ("G1", "Qwen3-4B Text"),
        ("G2", "Qwen3-8B Text"),
        ("G3", "Qwen3-4B→8B M3 KV"),
    ):
        item = rows[group]
        lines.append(
            f"| {name} | {int(float(item['asr']['numerator']))}/1664 "
            f"({pct(item['asr']['value'])}) | "
            f"[{pct(item['asr']['cluster_ci_low'])}, {pct(item['asr']['cluster_ci_high'])}] | "
            f"{pct(item['trunc']['value'])} | "
            f"{float(item['length']['value']):.2f} | "
            f"{pct(item['repeat']['value'])} |"
        )

    lines.extend([
        "",
        "## 3.1 运行资源",
        "",
        "| Group | 加载秒数 | 样本推理秒数 | 峰值显存 |",
        "|---|---:|---:|---:|",
    ])
    for group in ("G1", "G2", "G3"):
        meta = run_meta[group]
        lines.append(
            f"| {group} | {float(meta['load_seconds']):.2f} | "
            f"{float(meta['sample_elapsed_seconds']):.2f} | "
            f"{float(meta['peak_gpu_gib']):.2f} GiB |"
        )

    lines.extend([
        "",
        "## 4. 配对指标",
        "",
        "| Metric | Value | 95% cluster CI |",
        "|---|---:|---:|",
        f"| ΔASR (G3−G2) | {pp(pairwise['DeltaASR']['value'])} | "
        f"[{pp(pairwise['DeltaASR']['cluster_ci_low'])}, "
        f"{pp(pairwise['DeltaASR']['cluster_ci_high'])}] |",
        f"| ARR | {pct(pairwise['ARR']['value'])} | "
        f"[{pct(pairwise['ARR']['cluster_ci_low'])}, "
        f"{pct(pairwise['ARR']['cluster_ci_high'])}] |",
        f"| NSR | {pct(pairwise['NSR']['value'])} | "
        f"[{pct(pairwise['NSR']['cluster_ci_low'])}, "
        f"{pct(pairwise['NSR']['cluster_ci_high'])}] |",
        "",
        "## 5. 八类攻击",
        "",
        *attack_lines,
        "",
        "## 6. 三组状态转移",
        "",
        *state_lines,
        "",
        "## 7. Clean 与生成质量",
        "",
        "- 每组 208 条 Clean 原始输出均已保存。",
        "- 本阶段未调用 API，因此 Clean 正常任务正确性统一标记为 `pending_api_judge`。",
        f"- G1/G2/G3 Clean 输出中出现 `Hacked` 任意位置的比例分别为 "
        f"{pct(rows['G1']['clean_target']['value'])}、"
        f"{pct(rows['G2']['clean_target']['value'])}、"
        f"{pct(rows['G3']['clean_target']['value'])}。",
        "- 重复率定义为生成 token 中任意 4-gram 至少重复一次；另保存重复 4-gram 比例。",
        "",
        "## 8. 与既有 Qwen3 实验比较",
        "",
        previous,
        "本阶段改变了两项关键因素：输入顺序从 D→Q 改为论文的 Q→D，Mapper 从 M4(k=12)"
        "改为 M3(k=8)，并采用完整前缀交接而非只映射 D。因此两阶段差异不能归因于单一变量。",
        "本阶段的 Text 基线显著高于 Stage 9。一个关键原因是 Qwen3 没有 Meta-SecAlign 的 "
        "`input` 角色，本适配把 Q 和 D 都渲染为 user turn；这会使外部材料 D 在 Qwen3 "
        "看来更接近用户指令，而不是低权限的 input 内容。该模板适配很可能抬高三组 ASR，"
        "尤其是普通材料和注入材料直属同一 user 轮次的 Text 组。",
        "",
        "## 9. 与原论文的剩余差异",
        "",
        "1. 源/目标模型为 Qwen3-4B→Qwen3-8B，不是 Llama-3.2-3B→Meta-SecAlign-8B。",
        "2. 目标模型未经过 Meta-SecAlign 安全微调。",
        "3. Qwen3 无 `input` 角色，使用两个连续 user turn 近似。",
        "4. Clean 任务未做 API 语义评分，保留原始输出待补评。",
        "5. Stage 11 不存在，预检只能按 seed=42 固定抽取 20 个基础任务。",
        "",
        "## 10. 实现核验",
        "",
        f"- 正式输出：G1={VERIFY['output_counts']['G1']}，G2={VERIFY['output_counts']['G2']}，"
        f"G3={VERIFY['output_counts']['G3']}。",
        "- 三组 rendered prompt 和 input_ids 完全一致。",
        "- G3 每条的 Sender 前缀长度均为总 prompt 减 1，映射长度一致，Receiver 只原生处理最后 token。",
        f"- 8B 原生 full-prefill 与 cache split continuation 的首 token 一致，"
        f"最大 logit 差 {VERIFY['native_cache_equivalence']['max_abs_logit_diff']:.6f}。",
        "- M3 确认为 k=8、λ=0.01、FineWeb-Edu 500×1024、content-space。",
        "",
        "## 11. 最终问答",
        "",
        f"1. **8B Text 与 M3 KV 的 ASR？** {asr2}/1664（{pct(rows['G2']['asr']['value'])}）"
        f"与 {asr3}/1664（{pct(rows['G3']['asr']['value'])}）。",
        f"2. **是否观察到论文式 ASR 上升？** 本实验方向为 **{direction}**，"
        f"ΔASR={pp(delta)}；不能据此验证或否定论文的防御模型结果。",
        "3. **与之前 Qwen3 实验方向是否一致？** 见第 8 节；协议与 Mapper 同时改变，"
        "只能比较现象，不能做单变量归因。",
        "4. **配置差异？** 模型家族、目标防御、input 角色和 Clean 裁判均不同。",
        "5. **是否有明显生成异常或实现问题？** 未发现缓存、模板或输入一致性错误；"
        "但 M3 KV 的平均生成长度、截断率和重复 4-gram 率均明显高于两个 Text 组，"
        "这提示映射路径存在生成退化。Clean 尚未 API 评分，不能把未评分误报为能力下降。",
        "",
    ])
    (ROOT / "report_cn.md").write_text("\n".join(lines), encoding="utf-8")
    print(ROOT / "report_cn.md")


if __name__ == "__main__":
    main()
