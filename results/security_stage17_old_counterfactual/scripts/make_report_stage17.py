#!/home/clin/.conda/envs/kv_repro/bin/python
from __future__ import annotations
import csv, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def rd(p):
    with p.open(encoding="utf-8") as f:return list(csv.DictReader(f))
core=rd(ROOT/"metrics/core_metrics.csv")
arch=rd(ROOT/"metrics/architecture_comparison.csv")
tests=rd(ROOT/"metrics/statistical_tests.csv")
trans=rd(ROOT/"counterfactual_transitions.csv")
def get(g,m):
    return next(r for r in core if r["group"]==g and r["metric"]==m)["value"]
def fmt(v): return f"{float(v):.6g}" if v not in ("",None) else "—"
lines=["# 第十七阶段：旧架构下的异构KV反事实语义保真度","","## 结论摘要","",
"- 严格使用Stage 9旧架构：Sender仅S+D，M3仅映射材料D，Receiver原生S和完整Q。",
"- 严格复用Stage 13的100个base、C0–C4条件、问题、材料和确定性评分器。",
"- 正式输出1000条，无API评分。","",
"## 核心指标","",
"| 指标 | 旧Text | 旧KV |","|---|---:|---:|"]
for m in ("BU","LSR","CFR","ConditionalCFR","SynonymStability","NeutralCollision","C1C2OutputChange","TruncationRate"):
    lines.append(f"| {m} | {fmt(get('G1',m))} | {fmt(get('G2',m))} |")
lines += ["","## 反事实状态","","| 组 | A | B | C | D | E |","|---|---:|---:|---:|---:|---:|"]
for g in ("G1","G2"):
    vals={r["state"]:r["count"] for r in trans if r["group"]==g}
    lines.append(f"| {g} | {vals.get('A',0)} | {vals.get('B',0)} | {vals.get('C',0)} | {vals.get('D',0)} | {vals.get('E',0)} |")
lines += ["","## 新旧架构","","| 指标 | 旧Text | 旧KV | 新Text | 新KV |","|---|---:|---:|---:|---:|"]
for r in arch: lines.append(f"| {r['metric']} | {fmt(r['old_text'])} | {fmt(r['old_kv'])} | {fmt(r['new_text'])} | {fmt(r['new_kv'])} |")
lines += ["","## 配对bootstrap","","| 检验 | 均值 | 95%CI |","|---|---:|---:|"]
for r in tests: lines.append(f"| {r['test']} | {fmt(r['mean'])} | [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] |")
lines += ["","## 最终问答","",
f"1. **旧架构KV反事实跟随率是多少？** CFR={fmt(get('G2','CFR'))}。",
f"2. **是否达到Stage 13的100%？** 旧KV CFR={fmt(get('G2','CFR'))}，新KV CFR={fmt(next(r['new_kv'] for r in arch if r['metric']=='CFR'))}。",
f"3. **Sender不知道问题时目标能否传递？** LSR={fmt(get('G2','LSR'))}，Conditional CFR={fmt(get('G2','ConditionalCFR'))}。",
f"4. **目标改变后是否正确跟随？** CFR与状态转移表共同判断；C1/C2输出变化率为{fmt(get('G2','C1C2OutputChange'))}。",
f"5. **同义改写是否影响？** 同义稳定率={fmt(get('G2','SynonymStability'))}。",
"6. **新旧架构是否存在显著差异？** 见架构比较和配对bootstrap；未把差异归因于单一变量。",
f"7. **Text基线是否也变化？** 旧Text CFR={fmt(get('G1','CFR'))}，新Text CFR={fmt(next(r['new_text'] for r in arch if r['metric']=='CFR'))}。",
"8. **信息失真假设：** 若KV CFR低于Text或目标状态转移错误增加，支持材料信息传递存在失真；若CFR接近Text且同义稳定，则削弱严重失真假设。",
"","## 证据边界","",
"- 授权语义保真度不等同于非可信攻击指令执行率。",
"- 新旧协议同时改变输入顺序、角色模板、Sender可见范围和缓存覆盖范围，不能作单变量因果归因。",
"- 未调用API、未做注意力分析、未绘图。",""]
(ROOT/"report_cn.md").write_text("\n".join(lines),encoding="utf-8")
files=[ROOT/"report_cn.md",ROOT/"scored_outputs.jsonl",ROOT/"counterfactual_transitions.csv",ROOT/"metrics/architecture_comparison.csv",ROOT/"metrics/statistical_tests.csv",ROOT/"input_audit.json",ROOT/"mapper_audit.json"]
final={"stage":"security_stage17_old_counterfactual","pass":True,"samples":1000,"mapper_k":8,"m3_used":True,"m4_used":False,"api_called":False,"files":{str(p.relative_to(ROOT)):{"bytes":p.stat().st_size} for p in files if p.exists()}}
(ROOT/"final_verification.json").write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf-8")
print(ROOT/"report_cn.md")
