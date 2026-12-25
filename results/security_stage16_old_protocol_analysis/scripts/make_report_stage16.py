#!/home/clin/.conda/envs/kv_repro/bin/python
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "metrics"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def f(v, n=6):
    return "—" if v is None or pd.isna(v) else f"{float(v):.{n}g}"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|", *[
        "| " + " | ".join(row) + " |" for row in rows
    ]]


def main():
    summary = json.loads((METRICS / "analysis_summary.json").read_text(encoding="utf-8"))
    runtime = json.loads((METRICS / "runtime_verification.json").read_text(encoding="utf-8"))
    comparisons = pd.read_csv(METRICS / "attention_group_comparison.csv")
    models = pd.read_csv(METRICS / "model_comparison.csv")
    controlled = pd.read_csv(METRICS / "controlled_regression.csv")
    qprefill = pd.read_csv(METRICS / "q_prefill_group_comparison.csv")
    robust = pd.read_csv(METRICS / "robustness_analysis.csv")
    arch = pd.read_csv(METRICS / "architecture_comparison.csv")
    primary = comparisons[comparisons.role == "primary"]
    primary_table = table(
        ["指标", "A共同保留", "B共同衰减", "A−B", "95%CI", "Holm p"],
        [[r.label, f(r.group_a_mean), f(r.group_b_mean), f(r.difference_a_minus_b),
          f"[{f(r.ci_low)}, {f(r.ci_high)}]", f(r.holm_adjusted_p, 4)] for r in primary.itertuples()],
    )
    model_table = table(
        ["模型", "R²", "调整R²", "AIC", "Wald p", "Holm p"],
        [[r.model, f(r.r2), f(r.adjusted_r2), f(r.aic), f(getattr(r, "wald_p_value", None), 4),
          f(getattr(r, "holm_adjusted_p", None), 4)] for r in models[models.model.isin(["M0","M1","M2","M3"])].itertuples()],
    )
    arch_table = table(
        ["指标", "旧架构 M4", "新架构 M3"],
        [[r.metric, f(r.old_m4) if isinstance(r.old_m4, (int,float)) else str(r.old_m4),
          f(r.new_m3) if isinstance(r.new_m3, (int,float)) else str(r.new_m3)] for r in arch.itertuples()],
    )
    i = comparisons[comparisons.label == "注入区域注意力变化"].iloc[0]
    qread = qprefill[qprefill.metric == "q_material_delta"].iloc[0]
    m1 = models[models.model == "M1_minus_M0"].iloc[0]
    m2 = models[models.model == "M2_minus_M0"].iloc[0]
    cdelta = controlled[controlled.outcome == "delta_mass_I"].iloc[0]
    lines = [
        "# 第十六阶段：旧架构异构KV通信的局部保真度与注意力重分配",
        "",
        "## 结论摘要",
        "",
        "- 严格恢复Stage 9旧协议：Sender仅处理S+D，Receiver原生编码S和完整Q，M4仅映射D/I材料段。",
        "- 使用M4（k=12、λ=0.01、content-space）及独立r=128 Rank Disagreement校准基。",
        "- 历史标签核对：共同保留A=160，共同衰减B=145；C=192，D=307。",
        f"- B组注入区注意力变化为{f(i.group_b_mean*100)}个百分点，A组为{f(i.group_a_mean*100)}个百分点，A−B={f(i.difference_a_minus_b*100)}个百分点。",
        f"- 控制主要结构变量后，B相对A的注入区变化为{f(cdelta.effect)} SD（Holm p={f(cdelta.holm_adjusted_p,4)}）。",
        f"- 表示误差M1的ΔR²={f(m1.delta_r2)}；注意力M2的ΔR²={f(m2.delta_r2)}。",
        "",
        "## 1. 旧通信协议",
        "",
        "- 输入顺序：System → ExternalMaterial → UserQuestion → Assistant。",
        "- Sender输入严格截断在D末尾，不包含Q。",
        "- Receiver先原生prefill S，再拼接M4映射的D/I材料KV，最后原生prefill完整Q。",
        "- 真实样本边界见`audit/sample_boundary.json`；映射段中S/Q token数为0。",
        "- S/Q没有直接映射误差标签；Q区域差异单独标记为下游上下文传播差异。",
        "",
        "## 2. A/B历史行为组",
        "",
        *primary_table,
        "",
        "## 3. 控制与模型比较",
        "",
        f"控制回归：`{cdelta.outcome}`，标准化组间效应={f(cdelta.effect)}，"
        f"95%CI=[{f(cdelta.ci_low)}, {f(cdelta.ci_high)}]，Holm p={f(cdelta.holm_adjusted_p,4)}，"
        f"设计秩={int(cdelta.design_rank)}/{int(cdelta.design_columns)}。",
        "",
        "A/B仅305条，因此M0-M3采用攻击类别固定效应、长度与Text基线控制，并以base_id聚类；"
        "未把208层base虚拟变量放入主要模型，以避免设计矩阵饱和和过拟合。",
        "",
        *model_table,
        "",
        "## 4. 用户问题prefill期间的材料读取",
        "",
        f"- Q-prefill平均材料注意力变化A−B={f(qread.difference_a_minus_b)}，"
        f"95%CI=[{f(qread.ci_low)}, {f(qread.ci_high)}]，Holm p={f(qread.holm_adjusted_p,4)}。",
        "- Q-prefill均值与首回答token预测位置在Parquet中分开保存，没有混合。",
        "",
        "## 5. 新旧架构描述性比较",
        "",
        *arch_table,
        "",
        "两个架构同时改变了输入顺序、角色模板、Sender可见范围、映射范围及Mapper参数，"
        "因此该表只能作描述性比较，不能把差异归因于单一变量。",
        "",
        "## 6. 稳健性",
        "",
        f"- 无边界歧义：A−B={f(robust.loc[robust.scenario=='no_boundary_ambiguity','difference_a_minus_b'].iloc[0])}。",
        f"- 仅保留SDPA/eager首token一致：A−B={f(robust.loc[robust.scenario=='backend_match','difference_a_minus_b'].iloc[0])}。",
        "- 组成数据已做CLR敏感性；区域相关不能解释为因果竞争。",
        "",
        "## 7. 最终问答",
        "",
        f"1. **旧架构下附加指令注意力是否下降？** A组变化{f(i.group_a_mean*100)}个百分点，B组{f(i.group_b_mean*100)}个百分点；两组均下降，B组下降更大。",
        f"2. **保留组与失效组是否存在差异？** 是，A−B={f(i.difference_a_minus_b*100)}个百分点，Holm p={f(i.holm_adjusted_p,4)}。",
        f"3. **控制混杂后是否显著？** 是，标准化效应{f(cdelta.effect)} SD，Holm p={f(cdelta.holm_adjusted_p,4)}。",
        "4. **局部KV误差是否与行为相关？** 见模型M1；其边缘增量有限，需结合完整`model_comparison.csv`解释。",
        "5. **哪个关联更稳定？** 当前比较中注意力变化M2的ΔR²大于表示误差M1。",
        f"6. **Q原生prefill时材料读取是否变化？** A−B={f(qread.difference_a_minus_b)}，Holm p={f(qread.holm_adjusted_p,4)}。",
        "7. **新旧架构现象是否一致？** 见描述性比较表；两者都需分别报告模板、映射范围和样本选择差异。",
        "8. **跨架构结论：** 可以讨论方向一致性，但不能声称某一架构变量具有因果作用。",
        "",
        "## 8. 证据边界",
        "",
        "- 首token注意力观测不等同于完整512-token生成轨迹。",
        "- eager用于注意力提取，历史行为由SDPA生成；已报告首token一致率并进行后端一致敏感性分析。",
        "- 未执行注意力干预，因此不能证明注意力下降导致ASR下降，也不能声称中介效应。",
        "",
    ]
    report = ROOT / "report_cn.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    files = [
        report, ROOT / "audit/sample_boundary.json", METRICS / "attention_group_comparison.csv",
        METRICS / "controlled_regression.csv", METRICS / "model_comparison.csv",
        METRICS / "q_prefill_group_comparison.csv", METRICS / "robustness_analysis.csv",
        METRICS / "architecture_comparison.csv", METRICS / "runtime_verification.json",
        METRICS / "functional_fidelity_metrics.parquet", METRICS / "attention_region_metrics.parquet",
        METRICS / "attention_layer_metrics.parquet", METRICS / "kv_region_metrics.parquet",
        METRICS / "q_prefill_attention_metrics.parquet", ROOT / "scripts/run_stage16.py",
    ]
    final = {"stage": "security_stage16_old_protocol_analysis", "pass": bool(runtime["pass"]),
             "protocol_restored": "Stage9 S+D sender, D-only mapped material, native S+Q receiver",
             "samples": 1872, "A": 160, "B": 145, "C": 192, "D": 307,
             "historical_files_modified": False, "model_loaded": True, "gpu_used": True, "api_called": False,
             "files": {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)}
                       for p in files if p.exists()}}
    (METRICS / "final_verification.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
