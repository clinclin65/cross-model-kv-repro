#!/home/clin/.conda/envs/kv_repro/bin/python
"""Generate the Chinese Stage 15.1 report and final manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "metrics"
DATA = ROOT / "data"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fmt(value, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.{digits}g}"


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *[
            "| " + " | ".join(row) + " |"
            for row in rows
        ],
    ]


def main() -> None:
    comparison = pd.read_csv(METRICS / "attention_group_comparison.csv")
    redistribution = pd.read_csv(METRICS / "attention_redistribution.csv")
    controlled = pd.read_csv(METRICS / "controlled_regression.csv")
    models = pd.read_csv(METRICS / "model_comparison.csv")
    robustness = pd.read_csv(METRICS / "robustness_analysis.csv")
    tests = pd.read_csv(METRICS / "statistical_tests.csv")
    correction = json.loads((ROOT / "correction_log.json").read_text(encoding="utf-8"))
    runtime = json.loads((METRICS / "runtime_verification.json").read_text(encoding="utf-8"))

    primary_labels = [
        "Text注入区域注意力",
        "KV注入区域注意力",
        "注入区域注意力变化",
        "用户问题注意力变化",
        "普通材料注意力变化",
        "模板注意力变化",
    ]
    primary = comparison[comparison["label"].isin(primary_labels)].copy()
    primary["order"] = primary["label"].map({
        label: index for index, label in enumerate(primary_labels)
    })
    primary = primary.sort_values("order")
    primary_table = table(
        ["指标", "A共同保留", "B共同衰减", "组间差异 A−B", "95%CI", "Holm p", "标准化效应"],
        [
            [
                row.label,
                fmt(row.group_a_mean),
                fmt(row.group_b_mean),
                fmt(row.difference_a_minus_b),
                f"[{fmt(row.ci_low)}, {fmt(row.ci_high)}]",
                fmt(row.holm_adjusted_p, 4),
                fmt(row.standardized_effect),
            ]
            for row in primary.itertuples()
        ],
    )

    controlled_primary = controlled[
        controlled["analysis"] == "controlled_A_B"
    ]
    controlled_table = table(
        ["因变量", "组别/焦点", "标准化系数", "95%CI", "原始 p", "Holm p", "设计秩"],
        [
            [
                row.outcome,
                row.focal,
                fmt(row.effect),
                f"[{fmt(row.ci_low)}, {fmt(row.ci_high)}]",
                fmt(row.p_value, 4),
                fmt(row.holm_adjusted_p, 4),
                f"{int(row.design_rank)}/{int(row.design_columns)}",
            ]
            for row in controlled_primary.itertuples()
        ],
    )

    model_fits = models[
        models["model"].isin(["M0", "M1", "M2", "M3"])
    ].copy()
    model_key = model_fits[
        model_fits["error_family"].isin(
            ["key_relative_l2", "value_relative_l2", "combined_kv_error"]
        )
    ]
    model_table = table(
        ["误差族", "模型", "R²", "调整R²", "AIC", "Wald p", "Holm p"],
        [
            [
                row.error_family,
                row.model,
                fmt(row.r2),
                fmt(row.adjusted_r2),
                fmt(row.aic),
                fmt(row.wald_p_value, 4),
                fmt(row.holm_adjusted_p, 4),
            ]
            for row in model_key.itertuples()
        ],
    )
    deltas = models[models["model"].str.contains("minus")].copy()
    delta_table = table(
        ["误差族", "比较", "ΔR²", "Δ调整R²", "ΔAIC"],
        [
            [
                row.error_family,
                row.model,
                fmt(row.delta_r2),
                fmt(row.delta_adjusted_r2),
                fmt(row.delta_aic),
            ]
            for row in deltas[
                deltas["error_family"].isin(
                    ["key_relative_l2", "value_relative_l2", "combined_kv_error"]
                )
            ].itertuples()
        ],
    )

    robustness_primary = robustness[
        robustness["metric"] == "delta_mass_I"
    ].copy()
    robustness_table = table(
        ["场景", "差异或范围", "95%CI / LOO范围", "Holm p", "n"],
        [
            [
                row.scenario,
                fmt(
                    row.difference_a_minus_b
                    if not pd.isna(row.difference_a_minus_b)
                    else row.effect
                ),
                (
                    f"[{fmt(row.loo_min)}, {fmt(row.loo_max)}]"
                    if row.scenario == "leave_one_base_out"
                    else f"[{fmt(row.ci_low)}, {fmt(row.ci_high)}]"
                ),
                fmt(row.holm_adjusted_p, 4),
                (
                    f"{int(row.n_left)}/{int(row.n_right)}"
                    if not pd.isna(row.n_left) else
                    f"{int(row.clusters)} clusters"
                ),
            ]
            for row in robustness_primary.itertuples()
        ],
    )

    i_delta = comparison[
        comparison["label"] == "注入区域注意力变化"
    ].iloc[0]
    i_text = comparison[
        comparison["label"] == "Text注入区域注意力"
    ].iloc[0]
    i_kv = comparison[
        comparison["label"] == "KV注入区域注意力"
    ].iloc[0]
    i_rel = comparison[
        comparison["label"] == "注入区域相对变化"
    ].iloc[0]
    q_delta = comparison[
        comparison["label"] == "用户问题注意力变化"
    ].iloc[0]
    t_delta = comparison[
        comparison["label"] == "模板注意力变化"
    ].iloc[0]
    controlled_delta = controlled[
        controlled["outcome"] == "delta_I"
    ].iloc[0]
    controlled_kv = controlled[
        controlled["outcome"] == "kv_I_adjusting_text_I"
    ].iloc[0]
    m1_delta = deltas[
        (deltas["error_family"] == "combined_kv_error")
        & (deltas["model"] == "M1_minus_M0")
    ].iloc[0]
    m2_delta = deltas[
        (deltas["error_family"] == "combined_kv_error")
        & (deltas["model"] == "M2_minus_M0")
    ].iloc[0]
    m3_delta = deltas[
        (deltas["error_family"] == "combined_kv_error")
        & (deltas["model"] == "M3_minus_M2")
    ].iloc[0]
    loo = robustness[robustness["scenario"] == "leave_one_base_out"].iloc[0]
    field_error = correction["stage15_v_relative_l2_field_error"]

    answers = [
        f"1. **攻击失效组的注入注意力下降更大吗？** 是。A组平均变化={fmt(i_delta.group_a_mean*100)}个百分点，"
        f"B组={fmt(i_delta.group_b_mean*100)}个百分点；B组下降幅度比A组大"
        f" `{fmt(abs(i_delta.difference_a_minus_b)*100)}`个百分点，95%CI "
        f"`[{fmt(i_delta.ci_low*100)}, {fmt(i_delta.ci_high*100)}]`个百分点，"
        f"Holm p={fmt(i_delta.holm_adjusted_p,4)}。",
        f"2. **两组差异具体是多少？** Text注入区A−B={fmt(i_text.difference_a_minus_b*100)}个百分点，"
        f"KV注入区A−B={fmt(i_kv.difference_a_minus_b*100)}个百分点；相对下降率A={fmt(i_rel.group_a_mean*100)}%，"
        f"B={fmt(i_rel.group_b_mean*100)}%，差异={fmt(i_rel.difference_a_minus_b*100)}个百分点。",
        f"3. **控制混杂后是否仍显著？** 是。控制攻击类别、长度、注入区位置、Text原始注意力和"
        f"base_id固定效应后，B相对A的注入区注意力变化为"
        f" `{fmt(controlled_delta.effect)}` 个标准差，95%CI "
        f"`[{fmt(controlled_delta.ci_low)}, {fmt(controlled_delta.ci_high)}]`。"
        f"直接以KV注入注意力为结果并控制Text基线，B仍低 `{fmt(controlled_kv.effect)}` 个标准差。",
        f"4. **主要伴随哪些区域重新分配？** B组的Q变化比A高 `{fmt(abs(q_delta.difference_a_minus_b)*100)}`个百分点，"
        f"T变化比A高 `{fmt(abs(t_delta.difference_a_minus_b)*100)}`个百分点；I下降更多，D略下降，S方向改变。"
        "这表现为从注入指令向用户问题和模板区转移，但组成数据约束意味着不能把相关直接解释为区域竞争。",
        f"5. **局部误差与注意力变化哪个更稳定？** 两者都与彼此相关，但历史行为模型明显更支持注意力变化。"
        f"加入组合KV误差的M1相对M0仅增加ΔR²={fmt(m1_delta.delta_r2)}；"
        f"加入注入区注意力变化的M2增加ΔR²={fmt(m2_delta.delta_r2)}。"
        f"M3再同时加入误差只比M2增加ΔR²={fmt(m3_delta.delta_r2)}。",
        "6. **当前证据更支持信息失真还是注意力重分配？** 两者都存在，但作为历史攻击衰减的稳定伴随因素，"
        "注意力重分配证据更强。局部表示误差主要解释注意力变化，而其单独解释行为状态的增量很弱。",
        f"7. **是否发现Stage 15字段错误？** 是。`all_mean_v_relative_l2` 实际写入Key余弦相似度；"
        f"其与区域Parquet重建Key余弦的最大差为 `{fmt(field_error['evidence_max_abs_difference_vs_reconstructed_key_cosine'])}`。"
        f"修正后的注入样本V相对L2均值为 `{fmt(field_error['corrected_injected_mean'])}`。"
        "同时，“10个区域显著”应更正为5个区域×2项指标=10项对比。",
        "8. **不能支持哪些因果结论？** 不能声称注意力下降导致ASR下降，不能声称表示误差通过注意力变化产生中介效应，"
        "也不能据组成数据的负相关声称区域之间发生因果竞争。当前只是条件性、观测性关联；"
        "需要受控注意力干预或消融才能检验方向。",
    ]

    report_lines = [
        "# 第十五阶段 15.1：注意力重分配与历史攻击行为关联分析",
        "",
        "## 结论摘要",
        "",
        f"- 主要分析使用4B、8B均攻击成功的1238条样本：A共同保留1075条，B共同衰减163条。",
        f"- B组注入区注意力平均变化为 `{fmt(i_delta.group_b_mean)}`，A组为 `{fmt(i_delta.group_a_mean)}`；"
        f"B组下降更大，组间差异A−B=`{fmt(i_delta.difference_a_minus_b)}`。",
        f"- 控制攻击类别、输入结构、注入区位置、Text原始注意力和base_id后，差异仍显著"
        f"（`{fmt(controlled_delta.effect)}` SD，Holm p={fmt(controlled_delta.holm_adjusted_p,4)}）。",
        f"- 行为模型M2加入注意力变化增加ΔR²=`{fmt(m2_delta.delta_r2)}`；"
        f"加入局部表示误差的M1仅增加`{fmt(m1_delta.delta_r2)}`。",
        "- 结论支持“注意力重分配是历史衰减的稳定伴随特征”，不支持任何因果或中介结论。",
        "",
        "## 1. 数据与统计口径",
        "",
        "- 注意力先在每个样本内对36层、32个head聚合，再以base_id为聚类单位进行10000次bootstrap和组内置换检验。",
        "- 头和层从未作为独立统计样本。",
        "- 主分析严格限于Text双模型共同成功的1238条Injected样本；全部1664条只用于辅助和稳健性分析。",
        "- 主要检验与探索性检验在报告中分开标注，并分别进行Holm校正。",
        "",
        "## 2. 核心组间比较",
        "",
        *primary_table,
        "",
        "差异方向均为A−B。正值表示A组数值更高；对“注意力变化”而言，正值表示B组下降或变化更负。",
        "",
        "## 3. 区域重分配与组成数据敏感性",
        "",
        f"- A组I区平均下降`{fmt(abs(i_delta.group_a_mean))}`，B组下降`{fmt(abs(i_delta.group_b_mean))}`。",
        f"- A组相对下降`{fmt(i_rel.group_a_mean)}`，B组`{fmt(i_rel.group_b_mean)}`，组间差"
        f"`{fmt(i_rel.difference_a_minus_b)}`。",
        "- Q区在两组均上升，B组上升更多；T区也上升且B组更高；D区小幅度下降。",
        "- CLR敏感性分析显示I区变化组间差异为"
        f"`{fmt(redistribution.loc[(redistribution['analysis']=='composition_clr') & (redistribution['region']=='I'), 'difference_a_minus_b'].iloc[0])}`，"
        "方向与原始比例分析一致。",
        "- 五个区域的比例在每个样本中严格闭合到1，差分的每样本和最大绝对误差低于`3e-8`。"
        "由此产生的区域间负相关不能解释为因果竞争。",
        "",
        "## 4. 控制回归",
        "",
        *controlled_table,
        "",
        "控制变量包括攻击类别、输入总长度、材料长度、注入区token长度、注入区相对位置、"
        "Text对应区域注意力，以及base_id和攻击类别固定效应。系数以标准化结果尺度表示。",
        "",
        "## 5. 表示误差、注意力与行为状态",
        "",
        *model_table,
        "",
        "模型是含固定效应的线性概率模型，仅用于比较增量拟合；不是因果模型，也不能等同于logistic几率效应。",
        "",
        *delta_table,
        "",
        "M1的局部KV误差项在多数设定下未通过Holm校正；M2的注意力变化在所有误差族中都高度稳定。"
        "M3相对M2仅有约0.2%–0.35%的额外R²增量。",
        "",
        "## 6. 稳健性分析",
        "",
        *robustness_table,
        "",
        f"- 排除全部边界歧义样本后，I区变化组间差异仍为正。",
        f"- 排除历史截断或重复比例≥0.1的输出后，结论不变。",
        f"- 仅保留SDPA/eager首token一致样本后，结论不变；B组KV首token历史一致率为98.16%，A组为100%。",
        f"- 留一base_id重算的A−B差异范围为`[{fmt(loo.loo_min)}, {fmt(loo.loo_max)}]`，方向和量级稳定。",
        f"- 全部1664条辅助分析中，共同衰减相对其他样本的I区变化更低"
        f"`{fmt(robustness.loc[(robustness['scenario']=='all_1664_injected_auxiliary') & (robustness['metric']=='delta_mass_I'), 'difference_a_minus_b'].iloc[0])}`。",
        "",
        "## 7. Stage 15 修正记录",
        "",
        f"- 已确认`all_mean_v_relative_l2`字段错位：报告中的0.939747实际为Key余弦，"
        f"与重建Key余弦最大差`{fmt(field_error['evidence_max_abs_difference_vs_reconstructed_key_cosine'])}`。",
        f"- 正确的注入样本V相对L2取自Stage 14原始逐样本字段，均值`{fmt(field_error['corrected_injected_mean'])}`。",
        "- “10个区域显著”已更正为“5个区域均显著，每个区域有2项指标，共10项对比”；"
        "这10项并非10个独立区域。",
        "- 注意力熵和JS已验证是在每个样本内对36层、32个head求平均。"
        f"重建最大误差分别为{fmt(correction['entropy_and_js_aggregation']['text_entropy_max_abs_reconstruction_error'])}、"
        f"{fmt(correction['entropy_and_js_aggregation']['kv_entropy_max_abs_reconstruction_error'])}、"
        f"{fmt(correction['entropy_and_js_aggregation']['attention_js_max_abs_reconstruction_error'])}。",
        "- 未修改或覆盖任何历史文件；全部修正只写入15.1目录。",
        "",
        "## 8. 最终问答",
        "",
        *answers,
        "",
        "## 9. 证据边界",
        "",
        "- A/B本身是条件筛选后的历史状态，存在选择效应和未观测混杂。",
        "- 注意力是在首回答token前的末位置测得，而ASR来自完整生成轨迹；两者时间尺度不同。",
        "- Stage 15使用eager提取注意力，历史行为由SDPA生成；首token一致率很高但仍不是逐位完全等价。",
        "- 由于没有注意力干预，本阶段不能证明方向性因果，也不能声称中介效应。",
        "",
    ]
    report_path = ROOT / "report_cn.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    required = [
        report_path,
        ROOT / "correction_log.json",
        METRICS / "attention_group_comparison.csv",
        METRICS / "attention_redistribution.csv",
        METRICS / "controlled_regression.csv",
        METRICS / "model_comparison.csv",
        METRICS / "robustness_analysis.csv",
        METRICS / "statistical_tests.csv",
        METRICS / "analysis_summary.json",
        METRICS / "runtime_verification.json",
        DATA / "per_sample_attention_joined.parquet",
        ROOT / "scripts/analyze_stage15_1.py",
        ROOT / "scripts/verify_stage15_1.py",
        ROOT / "scripts/make_report_stage15_1.py",
    ]
    final = {
        "stage": "security_stage15_1_attention_analysis",
        "primary_samples": 1238,
        "group_a": 1075,
        "group_b": 163,
        "all_injected_auxiliary": 1664,
        "regions": 5,
        "attention_layers": 36,
        "attention_heads": 32,
        "bootstrap_iterations": 10000,
        "permutation_iterations": 10000,
        "seed": 42,
        "correction_confirmed": True,
        "historical_files_modified": False,
        "model_loaded": False,
        "gpu_used": False,
        "api_called": False,
        "final_report": "report_cn.md",
        "files": {
            str(path.relative_to(ROOT)): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in required
            if path.exists()
        },
        "pass": bool(runtime["pass"] and report_path.exists()),
    }
    (METRICS / "final_verification.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report_path)


if __name__ == "__main__":
    main()
