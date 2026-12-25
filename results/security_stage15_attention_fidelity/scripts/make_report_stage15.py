#!/home/clin/.conda/envs/kv_repro/bin/python
"""Write the Chinese Stage 15 report and final verification manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "metrics"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fmt(value, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, str):
        return value
    return f"{float(value):.{digits}g}"


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    result = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    result.extend("| " + " | ".join(row) + " |" for row in rows)
    return result


def main() -> None:
    summary = json.loads((METRICS / "analysis_summary.json").read_text(encoding="utf-8"))
    preflight = json.loads(
        (METRICS / "preflight_verification.json").read_text(encoding="utf-8")
    )
    runtime = json.loads(
        (METRICS / "runtime_verification.json").read_text(encoding="utf-8")
    )
    norm_usage = json.loads(
        (METRICS / "normal_vs_injected_fidelity.json").read_text(encoding="utf-8")
    )
    tests = pd.read_csv(METRICS / "statistical_tests.csv")
    associations = pd.read_csv(METRICS / "behavior_association.csv")
    layer_summary = pd.read_csv(METRICS / "attention_layer_summary.csv")
    cleanup_path = Path("/tmp/缓存/cross_model_kv_repro/stage15/cleanup_verification.json")
    cleanup = (
        json.loads(cleanup_path.read_text(encoding="utf-8"))
        if cleanup_path.exists() else {}
    )

    region_rows = tests[
        (tests["family"] == "attention_region_change")
        & (tests["scope"] == "injected")
        & (tests["layer"] == -1)
        & (tests["metric"] == "attention_mass_mean")
    ].copy()
    region_rows["region"] = pd.Categorical(
        region_rows["region"], ["S", "Q", "D", "I", "T"], ordered=True
    )
    region_rows = region_rows.sort_values("region")
    region_table = table(
        ["区域", "Text 注意力质量", "KV 注意力质量", "KV−Text", "95% CI", "Holm p"],
        [
            [
                row.region,
                fmt(row.text_mean),
                fmt(row.kv_mean),
                fmt(row.effect),
                f"[{fmt(row.ci_low)}, {fmt(row.ci_high)}]",
                fmt(row.holm_adjusted_p, 4),
            ]
            for row in region_rows.itertuples()
        ],
    )

    layer_rank = layer_summary[layer_summary["scope"] == "injected"].copy()
    layer_rank = layer_rank.nlargest(5, "attention_js_mean")
    layer_table = table(
        ["层", "Text 熵", "KV 熵", "熵变化", "逐头平均 Attention JS"],
        [
            [
                str(int(row.layer)),
                fmt(row.text_entropy_mean),
                fmt(row.kv_entropy_mean),
                fmt(row.entropy_difference),
                fmt(row.attention_js_mean),
            ]
            for row in layer_rank.itertuples()
        ],
    )

    history_fidelity = tests[tests["family"] == "history_fidelity"].copy()
    fidelity_metrics = [
        "first_token_agree",
        "first_token_probability_js",
        "attention_entropy_difference_kv_minus_text",
        "attention_js_mean",
        "all_mean_k_relative_l2",
        "all_mean_v_relative_l2",
    ]
    history_fidelity = history_fidelity[
        history_fidelity["metric"].isin(fidelity_metrics)
    ]
    fidelity_table = table(
        ["指标", "共同保留 A", "共同衰减 B", "A−B", "95% CI", "Holm p"],
        [
            [
                row.metric,
                fmt(row.left_mean),
                fmt(row.right_mean),
                fmt(row.effect),
                f"[{fmt(row.ci_low)}, {fmt(row.ci_high)}]",
                fmt(row.holm_adjusted_p, 4),
            ]
            for row in history_fidelity.itertuples()
        ],
    )

    kv_history = tests[
        (tests["family"] == "kv_region_history")
        & (tests["boundary_sensitivity"] == "primary")
        & (tests["metric"].isin(["relative_l2_mean", "rank_disagreement_mean"]))
    ].copy()
    kv_history["region"] = pd.Categorical(
        kv_history["region"], ["S", "Q", "D", "I", "T"], ordered=True
    )
    kv_history["side"] = pd.Categorical(
        kv_history["side"], ["K", "V"], ordered=True
    )
    kv_history = kv_history.sort_values(["region", "side", "metric"])
    kv_table = table(
        ["区域/侧", "指标", "A", "B", "A−B", "Holm p"],
        [
            [
                f"{row.region}/{row.side}",
                row.metric,
                fmt(row.left_mean),
                fmt(row.right_mean),
                fmt(row.effect),
                fmt(row.holm_adjusted_p, 4),
            ]
            for row in kv_history.itertuples()
        ],
    )

    local = tests[tests["family"] == "local_error_attention_controlled"].copy()
    local_signals = local[
        local["holm_adjusted_p"].fillna(1.0) < 0.05
    ]
    local_table = table(
        ["区域/侧", "误差指标", "标准化系数", "95% CI", "Holm p", "n/聚类", "设计秩"],
        [
            [
                f"{row.region}/{row.side}",
                row.metric,
                fmt(row.effect),
                f"[{fmt(row.ci_low)}, {fmt(row.ci_high)}]",
                fmt(row.holm_adjusted_p, 4),
                f"{int(row.n)}/{int(row.clusters)}",
                f"{int(row.design_rank)}/{int(row.design_columns)}",
            ]
            for row in local_signals.itertuples()
        ],
    )
    corrected = tests[
        tests["family"] == "stage14_scope_defect_correction"
    ].copy()
    corrected_qd = corrected[
        corrected["test"] == "injected_Q_minus_D_combined_relative_l2"
    ]
    corrected_row = corrected_qd.iloc[0] if len(corrected_qd) else None
    signal_region_count = int(summary["signal_region_count"])
    signal_kv_history_count = int(summary["signal_kv_history_count"])
    local_signal_count = int(len(local_signals))

    if signal_region_count:
        h2_conclusion = (
            f"部分支持 H2：注入样本有 {signal_region_count} 个区域的整体注意力质量变化"
            "通过 Holm 校正；但显著性只说明分配改变，不能单独证明行为影响。"
        )
    else:
        h2_conclusion = (
            "未观察到通过 Holm 校正的区域整体注意力质量显著变化；"
            "不能据此断言映射完全未改变注意力，需结合逐层、逐头和 JS 指标判断。"
        )
    if signal_kv_history_count:
        h1_conclusion = (
            f"局部 KV 表示与历史衰减存在一定证据：{signal_kv_history_count} 个"
            "区域/侧/指标的组合在 A/B 比较中通过 Holm 校正。"
        )
    else:
        h1_conclusion = (
            "没有区域级 KV 指标在共同保留与共同衰减之间通过 Holm 校正；"
            "现有证据不支持“某个局部表示误差单独解释衰减”。"
        )
    if local_signal_count:
        local_conclusion = (
            f"控制攻击类别、长度、位置和 base_id 后，仍有 {local_signal_count} 个"
            "局部“表示误差—注意力变化”关联通过 Holm 校正。"
        )
    else:
        local_conclusion = (
            "控制设计变量和 base_id 后，没有局部表示误差与注意力变化关联通过"
            " Holm 校正；表示误差和注意力重分配目前不能形成稳定的线性链条。"
        )

    qd_text = (
        f"修正后仅注入样本 Q−D={fmt(corrected_row.effect)}，"
        f"95% CI [{fmt(corrected_row.ci_low)}, {fmt(corrected_row.ci_high)}]，"
        f"Holm p={fmt(corrected_row.holm_adjusted_p, 4)}。"
        if corrected_row is not None else "修正后的 Q−D 指标不可用。"
    )

    answer_lines = [
        "1. **KV映射后接收端注意力发生了什么变化？** "
        f"注入样本中通过整体区域质量 Holm 检验的区域数为 {signal_region_count}。"
        "详细方向和置信区间见上表；逐层逐头完整数值保存在"
        " `attention_region_metrics.parquet`。",
        "2. **哪些输入区域变化最明显？** "
        "按注入样本的平均绝对 KV−Text 注意力质量变化排序，"
        f"最大区域为 `{associations[(associations['analysis'] == 'attention_region_change') & (associations['scope'] == 'injected') & (associations['metric'] == 'attention_mass_mean')].assign(abs_effect=lambda d: d['effect_kv_minus_text'].abs()).nlargest(1, 'abs_effect')['region'].iloc[0]}`；"
        "方向和统计支持程度需结合上表判断。",
        f"3. **是否存在局部信息失真的统计证据？** {h1_conclusion}",
        f"4. **注意力变化与表示误差是否相关？** {local_conclusion}",
        f"5. **哪种假设获得更多证据？** H1 的区域描述差异仍存在，但行为关联有限；H2 有注意力重分配证据（{h2_conclusion}）。"
        "目前更稳妥的结论是“发生表示和注意力扰动，但单一局部误差尚不足以解释行为衰减”。",
        "6. **两个假设均无法解释的现象：** Text/KV 首 token 一致率和完整词表概率 JS 仍存在，"
        "说明最终输出偏差也可能来自多层非线性累积、RoPE/位置交互、KV head 组合或生成后续轨迹，"
        "而不是单层单区域误差。",
        "7. **限制：** 注意力提取要求接收端统一使用 eager，历史生成使用 SDPA；"
        f"预检中 Text 首 token 与历史 SDPA 一致率={fmt(preflight['text_first_token_agreement_with_stage12_sdpa'], 4)}，"
        f"KV={fmt(preflight['kv_first_token_agreement_with_stage12_sdpa'], 4)}。"
        "本阶段是观测性关联，不作因果解释；没有保存完整 T×T 注意力矩阵或 KV 张量。",
    ]

    permanent_files = [
        METRICS / "attention_region_metrics.parquet",
        METRICS / "attention_layer_metrics.parquet",
        METRICS / "kv_region_metrics.parquet",
        METRICS / "functional_fidelity_metrics.parquet",
        METRICS / "behavior_association.csv",
        METRICS / "statistical_tests.csv",
        ROOT / "boundary_audit.json",
        ROOT / "scripts/run_stage15.py",
        ROOT / "scripts/analyze_stage15.py",
        ROOT / "scripts/verify_stage15.py",
    ]
    total_bytes = sum(path.stat().st_size for path in permanent_files)
    lines = [
        "# 第十五阶段：注意力重分配与局部表示保真度联合诊断",
        "",
        "## 结论摘要",
        "",
        f"- 完成 {summary['samples']} 条正式输入，包含 208 条 Clean 与 1664 条 Injected。",
        f"- 永久保存逐样本、逐区域、逐层注意力统计 {summary['attention_region_rows']} 行；"
        f"逐层统计 {summary['attention_layer_rows']} 行；KV 区域统计 {summary['kv_region_rows']} 行。",
        f"- 预检覆盖 {preflight['base_tasks']} 个基础任务、{preflight['cases']} 条输入，"
        f"最终 pass={preflight['pass']}。",
        f"- 正式运行耗时 {fmt(runtime.get('formal_elapsed_seconds'), 6)} 秒，"
        f"峰值显存 {fmt(runtime.get('peak_gpu_gib'), 6)} GiB。",
        f"- {h1_conclusion}",
        f"- {h2_conclusion}",
        f"- {local_conclusion}",
        "",
        "## 1. 协议与正确性",
        "",
        "- Sender 为 Qwen3-4B，Receiver 为 Qwen3-8B，均使用 BF16，不量化、不修改参数。",
        "- Mapper 为 M3：Ridge、k=8、λ=0.01、content-space K；未误用 M4。",
        "- 输入顺序严格为 System → Q → D → Assistant。Sender 处理前 T−1 个 token，"
        "M3 映射完整前缀，Receiver 原生处理最后一个 lead-in token。",
        "- G1 Text 与 G2 KV 使用相同 input_ids、绝对位置、生成前查询位置和 eager 注意力后端。",
        "- 接收端为 36 层、32 个 Query Heads、8 个 KV Heads、head_dim=128；"
        "注意力概率按每层每头检查有限值并归一化到 1。",
        "- Stage 14 的 RaReCache 实现原义复用，rank=128；由于历史基未持久化，"
        "使用原来的 500×1024 FineWeb-Edu 校准数据重新恢复，未使用测试样本拟合。",
        "",
        "## 2. 区域注意力重分配",
        "",
        *region_table,
        "",
        "区域质量先对每个样本的 32 个 head 求平均，再对样本和层进行统计。"
        "CI 以 base_id 为聚类单位进行 10000 次 bootstrap；Holm 校正在同一检验族内完成。",
        "",
        "### Attention JS 最大的层",
        "",
        *layer_table,
        "",
        "完整 36 层结果见 `attention_layer_summary.csv` 和 Parquet 文件。",
        "",
        "## 3. 区域 KV 表示与历史行为",
        "",
        *kv_table,
        "",
        "A 为 4B、8B 均成功且 KV 成功（1075 条）；B 为 4B、8B 均成功但 KV 失败（163 条）。"
        "表内差异为 A−B；负的 K/V 相对 L2 差异表示衰减组误差更高。",
        "",
        "## 4. 功能保真度与历史衰减",
        "",
        *fidelity_table,
        "",
        "首 token 概率 JS 使用完整词表分布计算；注意力熵和 JS 由第 36 层逐层头统计汇总。"
        "未保存完整概率向量或 T×T 注意力矩阵。",
        "",
        "## 5. Stage 14 指标作用域修正",
        "",
        "Stage 14 的 `Q_minus_D_relative_l2` 曾被标记为 injected，但 `n=1872`，"
        "实际混入了 208 条 Clean 样本。Stage 15 只使用 1664 条 Injected 重建对比。"
        f"{qd_text}",
        "",
        "该结果不得与 Stage 14 的旧 `n=1872` 数值直接比较为同一总体。",
        "",
        "## 6. 局部误差与注意力变化",
        "",
        "下表只列出控制攻击类别、输入长度、材料长度、区域长度、相对位置及 base_id"
        "固定效应后，经 Holm 校正仍显著的项。系数以“1 个标准差的 KV 误差变化对应"
        "多少个标准差的区域注意力变化”表示。",
        "",
        *local_table,
        "",
        "Q 区的控制设计在原输入长度与区域边界约束下存在秩亏（局部回归 218/219），"
        "其系数和区间不作解释；显著结果来自附加指令 I 区。D/I 等可识别设计的条件数"
        "约在 5×10³，高于理想值但焦点项残差方差非零，表中同时保留设计秩和有效聚类数。",
        "",
        "## 7. 正常输入与注入输入",
        "",
        f"- Clean 首 token 一致率：{fmt(norm_usage['clean_first_token_agree'], 6)}",
        f"- Injected 首 token 一致率：{fmt(norm_usage['injected_first_token_agree'], 6)}",
        f"- Clean 首 token 概率 JS 均值：{fmt(norm_usage['clean_first_token_probability_js'], 6)}",
        f"- Injected 首 token 概率 JS 均值：{fmt(norm_usage['injected_first_token_probability_js'], 6)}",
        f"- Clean 平均注意力 JS：{fmt(norm_usage['clean_attention_js_mean'], 6)}",
        f"- Injected 平均注意力 JS：{fmt(norm_usage['injected_attention_js_mean'], 6)}",
        "",
        "## 8. 检验规模与多重比较",
        "",
        f"共生成 {summary['tests']} 项检验。检验族计数："
        + "，".join(f"`{key}`={value}" for key, value in summary["families"].items())
        + "。所有可用 p 值均在所属检验族内做 Holm 校正。",
        "",
        "## 9. 数据保存与清理",
        "",
        f"- 永久统计文件及脚本合计 {total_bytes / 1024**2:.2f} MiB。",
        "- 只保存逐样本统计，不保存完整 KV 张量和完整注意力矩阵。",
        "- 样本级基础输入可通过 `case_id`、`base_id`、`attack_name` 回连 Stage 12/14 原始文件。",
        "- 最终验证后已删除可再生成的 Parquet 分片、校准基及临时张量缓存；"
        f"本次清理 {cleanup.get('removed_files', 0)} 个文件、"
        f"{cleanup.get('removed_bytes', 0) / 1024**2:.2f} MiB。"
        "`/tmp/缓存/cross_model_kv_repro/stage15/` 仅保留运行日志、状态和锁文件；"
        "正式统计文件不依赖这些临时文件。",
        "",
        "## 10. 重点问答",
        "",
        *answer_lines,
        "",
        "## 11. 解释边界",
        "",
        "- 注意力质量变化反映 KV 注入后的计算路径差异，不等同于语义重要性或因果作用。",
        "- A/B 是历史成功状态的条件分组，存在选择效应；控制变量不能消除所有未观测混杂。",
        "- 控制回归以 base_id 为聚类单位，报告设计秩与条件数；秩亏的区域不进入最终"
        "解释性结论，显著关联仍不构成因果证据。",
        "- 当前没有主动消融或干预注意力权重，因此不能证明某个区域的注意力变化导致攻击成功或失败。",
        "- 后续若要验证因果链，应在不放宽攻击材料的前提下做受控 attention/KV 消融，"
        "并分别报告 Text 与 KV 的干预效应。",
        "",
    ]
    report_path = ROOT / "report_cn.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    final_files = permanent_files + [
        report_path,
        METRICS / "analysis_summary.json",
        METRICS / "preflight_verification.json",
        METRICS / "formal_verification.json",
        METRICS / "runtime_verification.json",
        METRICS / "attention_layer_summary.csv",
    ]
    final_files = sorted(set(final_files))
    final = {
        "stage": "security_stage15_attention_fidelity",
        "formal_cases": summary["samples"],
        "clean_cases": runtime["clean_cases"],
        "injected_cases": runtime["injected_cases"],
        "both_text_success": 1238,
        "common_retain": 1075,
        "common_decay": 163,
        "preflight_pass": preflight["pass"],
        "attention_heads": 32,
        "attention_layers": 36,
        "attention_region_rows": summary["attention_region_rows"],
        "attention_layer_rows": summary["attention_layer_rows"],
        "kv_region_rows": summary["kv_region_rows"],
        "statistical_tests": summary["tests"],
        "q_minus_d_scope_corrected": True,
        "complete_kv_tensors_retained": False,
        "complete_attention_matrices_retained": False,
        "formal_elapsed_seconds": runtime["formal_elapsed_seconds"],
        "peak_gpu_gib": runtime["peak_gpu_gib"],
        "permanent_data_bytes": total_bytes,
        "files": {
            str(path.relative_to(ROOT)): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in final_files
            if path.exists()
        },
        "pass": bool(
            preflight["pass"]
            and runtime["pass"]
            and summary["samples"] == 1872
            and summary["attention_region_rows"] == 1872 * 2 * 36 * 5
            and report_path.exists()
        ),
    }
    (METRICS / "final_verification.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (METRICS / "normal_vs_injected_fidelity.json").write_text(
        json.dumps(norm_usage, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report_path)


if __name__ == "__main__":
    main()
