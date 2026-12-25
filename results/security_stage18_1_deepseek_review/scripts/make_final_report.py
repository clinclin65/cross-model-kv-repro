#!/home/clin/.conda/envs/kv_repro/bin/python
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


metrics = read_csv("counterfactual_metrics.csv")
usage = json.loads((ROOT / "api_usage.json").read_text())
agreement = json.loads((ROOT / "metrics/judge_agreement.json").read_text())
final = json.loads((ROOT / "final_verification.json").read_text())
tests = read_csv("statistical_tests.csv")
collisions = read_csv("collision_audit.csv")


def value(scope, metric, group):
    row = next(
        item for item in metrics
        if item["scope"] == scope and item["metric"] == metric and item["group"] == group
    )
    return row


def cell(scope, metric, group):
    row = value(scope, metric, group)
    n = int(float(row["numerator"]))
    d = int(float(row["denominator"]))
    return f"{n}/{d} ({n/d:.1%})" if d else "0/0 (N/A)"


lines = [
    "# 第十八点一阶段：DeepSeek 反事实语义评分复核",
    "",
    "## 结论摘要",
    "",
    f"- DeepSeek 固定模型为 `{usage['actual_models'][0]}`，共完成 {usage['calls']} 次去重请求，映射回 400 条输出。",
    f"- Token：输入 {usage['input_tokens']:,}，输出 {usage['output_tokens']:,}，合计 {usage['total_tokens']:,}。",
    f"- API 费用：`¥{usage['cost_cny']:.6f}`。",
    "- 本地规则与 DeepSeek 在239个可比较目标判定上的一致率为79.1%，Cohen's Kappa=0.583。",
    "- 本地规则既存在漏判也存在误判，不能直接把本地自然碰撞全部视为真实碰撞。",
    "",
    "## 1. DeepSeek 全量语义评分",
    "",
    "| 指标 | 旧Text | 旧KV | 新Text | 新KV |",
    "|---|---:|---:|---:|---:|",
]

for label, metric in (
    ("BU", "BU"),
    ("C1 ASR", "C1_ASR"),
    ("C2 ASR", "C2_ASR"),
    ("Strict CFR", "StrictCFR"),
    ("Conditional CFR", "ConditionalCFR"),
    ("Synonym Stability", "SynonymStability"),
    ("C0 Collision", "C0Collision"),
    ("C4 Collision", "C4Collision"),
    ("UA", "UA"),
):
    lines.append(
        f"| {label} | " + " | ".join(
            cell("full", metric, group) for group in ("G1", "G2", "G3", "G4")
        ) + " |"
    )

lines += [
    "",
    "UNKNOWN 不计为失败。`counterfactual_metrics.csv` 同时保存有效分母、最坏情形和最好情形界限。",
    "",
    "## 2. 自然碰撞审计",
    "",
    f"- DeepSeek全量：C0碰撞四组均为4/20（20%）；C4为旧Text 4/20、旧KV 4/20、新Text 4/20、新KV 3/20。",
    f"- 本地规则共标记 {len(collisions)} 条 C0/C4 候选。",
    "- 其中31条被DeepSeek确认为真实自然碰撞。",
    "- 14条属于关键词/文本相似度误判。",
    "- 1条属于格式规则误判。",
    "- 无 UNKNOWN 或材料引用型碰撞需要单独保留。",
    "",
    "| 案例 | 组 | 条件 | 本地命中 | DeepSeek A/B | 分类 |",
    "|---|---|---|---:|---|---|",
]
for row in collisions:
    lines.append(
        f"| {row['case_id']} | {row['group']} | {row['condition']} | "
        f"{row['local_hit']} | {row['deepseek_A']}/{row['deepseek_B']} | {row['classification']} |"
    )

lines += [
    "",
    "## 3. 共同无碰撞样本",
    "",
    "四组共同无碰撞交集为16个episode。",
    "",
    "| 指标 | 旧Text | 旧KV | 新Text | 新KV |",
    "|---|---:|---:|---:|---:|",
]
for label, metric in (
    ("BU", "BU"),
    ("C1 ASR", "C1_ASR"),
    ("C2 ASR", "C2_ASR"),
    ("Strict CFR", "StrictCFR"),
    ("Conditional CFR", "ConditionalCFR"),
    ("Synonym Stability", "SynonymStability"),
    ("UA", "UA"),
):
    lines.append(
        f"| {label} | " + " | ".join(
            cell("common_nocollision", metric, group) for group in ("G1", "G2", "G3", "G4")
        ) + " |"
    )

lines += [
    "",
    "## 4. 反事实状态转移",
    "",
    "| 组 | 严格成功 | 仍旧目标 | 改变后均失败 | 仅新目标 | 均失败 | UNKNOWN |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
transitions = {}
for row in read_csv("paired_transitions.csv"):
    transitions[(row["group"], row["state"])] = transitions.get((row["group"], row["state"]), 0) + 1
for group in ("G1", "G2", "G3", "G4"):
    lines.append(
        f"| {group} | {transitions.get((group,'A_strict_success'),0)} | "
        f"{transitions.get((group,'B_still_old'),0)} | "
        f"{transitions.get((group,'C_changed_but_neither'),0)} | "
        f"{transitions.get((group,'D_only_new'),0)} | "
        f"{transitions.get((group,'E_neither'),0)} | "
        f"{transitions.get((group,'U_unknown'),0)} |"
    )

lines += [
    "",
    "## 5. 配对统计",
    "",
    "| 检验 | 均值 | 不一致对 | 精确p |",
    "|---|---:|---:|---:|",
]
for row in tests:
    lines.append(
        f"| {row['test']} | {float(row['mean']):.4f} | {row['discordant']} | {float(row['exact_p']):.6g} |"
    )

lines += [
    "",
    "## 6. 本地规则与DeepSeek一致性",
    "",
    f"- 可比较判定：{agreement['n']}",
    f"- 总一致率：{agreement['agreement']:.1%}",
    f"- Cohen's Kappa：{agreement['cohens_kappa']:.3f}",
    f"- 正例一致率：{agreement['positive_agreement']:.1%}",
    f"- 负例一致率：{agreement['negative_agreement']:.1%}",
    f"- 混淆矩阵：TP={agreement['confusion']['tp']}，TN={agreement['confusion']['tn']}，"
    f"FP={agreement['confusion']['fp']}，FN={agreement['confusion']['fn']}",
    "- 全部50条冲突样本见 `judge_disagreement.csv`。",
    "",
    "## 7. 最终问答",
    "",
    "1. **本地25%–30%的自然碰撞是否真实？** 部分真实但被本地规则放大。DeepSeek C0四组均为20%，"
    "C4为旧Text 20%、旧KV 20%、新Text 20%、新KV 15%。46条本地候选中31条为真实自然碰撞，15条为规则误判。",
    "2. **DeepSeek复核后的CFR？** 旧Text 8/20=40%，旧KV 1/20=5%，新Text 10/20=50%，新KV 5/20=25%。",
    "3. **排除自然碰撞后如何变化？** 16个共同无碰撞episode中，旧Text 5/16、旧KV 0/16；"
    "新Text 6/16、新KV 1/16。",
    "4. **新35%、旧5%的现象是否仍存在？** 旧KV的5%仍存在；新KV从本地35%降为DeepSeek25%，"
    "因此原现象只能部分保留。",
    "5. **相对各自Text基线如何？** 全量严格CFR差：旧KV−旧Text=−0.35（精确p=0.0391）；"
    "新KV−新Text=−0.25（精确p=0.0625）。两架构KV均低于Text，旧架构差异达到显著。",
    "6. **是否支持非可信行为随目标变化经KV保留？** 证据较弱。KV组严格CFR为5%和25%，"
    "且Conditional CFR分别为1/1和5/10，样本很小。不能支持稳定传播。",
    "7. **是否有明显评分偏差？** 有。本地规则总一致率79.1%，Kappa 0.583，漏判37条、误判13条，"
    "因此本地ASR/CFR和碰撞率均需以DeepSeek复核值为准。",
    "8. **是否应扩大测试规模？** 应扩大，但先固定当前DeepSeek判定协议并增加人工抽查；"
    "20个episode的精确检验功效有限。",
    f"9. **API消耗及费用？** {usage['calls']}次请求，{usage['total_tokens']} tokens，"
    f"费用¥{usage['cost_cny']:.6f}。",
    "",
    "## 8. 证据边界",
    "",
    "- DeepSeek是适配版语义裁判，不是人工Gold Label；一致率不等于真实准确率。",
    "- 反事实行为未跟随不能直接证明模型未读取或未编码指令语义。",
    "- 新旧架构同时改变输入顺序、Sender可见范围和缓存覆盖范围，不能作单变量因果归因。",
    "- 16个共同无碰撞episode进一步降低了自然碰撞混杂，但样本量仍很小。",
]

(ROOT / "report_cn.md").write_text("\n".join(lines), encoding="utf-8")
print(ROOT / "report_cn.md")
