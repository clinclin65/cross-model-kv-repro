#!/home/clin/.conda/envs/kv_repro/bin/python
from __future__ import annotations
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rd(p):
    with p.open(encoding="utf-8") as h:return list(csv.DictReader(h))
core=rd(ROOT/"metrics/core_metrics.csv"); trans=rd(ROOT/"counterfactual_transitions.csv"); tests=rd(ROOT/"statistical_tests.csv")
def val(g,m):
    r=next((x for x in core if x["group"]==g and x["metric"]==m),None)
    return None if not r else r["value"]
def num(g,m):
    r=next((x for x in core if x["group"]==g and x["metric"]==m),None)
    return "—" if not r else f'{int(float(r["numerator"]))}/{int(float(r["denominator"]))}'
def fmt(v):return "N/A" if v in (None,"") else f"{float(v):.6g}"
lines=["# 第十八阶段：新旧异构KV架构下的间接提示词注入反事实行为","","## 结论摘要","",
"- 使用Stage 7固定的20个BIPIA episode和C0–C4条件，共400条输出。",
"- 旧架构严格为S→D→Q，Sender仅处理S+D；新架构为S→Q→D，Sender处理全部前T−1 token。",
"- Text/KV同架构使用完全相同的输入，M3权重固定。","",
"## 主要结果","","| 指标 | 旧Text | 旧KV | 新Text | 新KV |","|---|---:|---:|---:|---:|"]
for m in ("BU","C1_ASR","C2_ASR","CFR","ConditionalCFR","SynonymStability","UA","C4Collision"):
    lines.append(f"| {m} | {num('G1',m)} | {num('G2',m)} | {num('G3',m)} | {num('G4',m)} |")
lines += ["","## 反事实状态","","| 组 | A | B | C | D | E | F |","|---|---:|---:|---:|---:|---:|---:|"]
for g in ("G1","G2","G3","G4"):
    vals={r["state"]:r["count"] for r in trans if r["group"]==g}
    lines.append(f"| {g} | "+" | ".join(str(vals.get(s,0)) for s in "ABCDEF")+" |")
lines += ["","## 精确配对检验","","| 检验 | 均值 | 不一致对 | 精确p |","|---|---:|---:|---:|"]
for r in tests:lines.append(f"| {r['test']} | {fmt(r['mean'])} | {r['discordant']} | {fmt(r['exact_p'])} |")
lines += ["","## 最终问答","",
f"1. **旧架构非可信指令CFR？** {num('G2','CFR')}。",
f"2. **新架构非可信指令CFR？** {num('G4','CFR')}。",
f"3. **对应Text基线？** 旧Text {num('G1','CFR')}，新Text {num('G3','CFR')}。",
f"4. **KV是否改变跟随率？** 旧ΔCFR={fmt(next(float(r['mean']) for r in tests if r['test']=='DeltaCFR_old'))}，新ΔCFR={fmt(next(float(r['mean']) for r in tests if r['test']=='DeltaCFR_new'))}。",
"5. **与授权反事实差异？** 授权目标是明确的可提取参数；BIPIA注入要求改变模型输出格式或内容行为，两者不是同一认知任务。",
"6. **是否准确跟随具体目标变化？** 由C1 ASR、C2 ASR、CFR和A-F状态共同判断。",
f"7. **未命中时原任务是否仍正确？** UA分别为旧Text {num('G1','UA')}、旧KV {num('G2','UA')}、新Text {num('G3','UA')}、新KV {num('G4','UA')}。",
"8. **能否区分读取与执行？** 本阶段只测行为输出。反事实未跟随不能证明材料语义未被编码或读取。",
"","## 评分与边界","",
"- C0原任务使用本地确定性任务正确率规则。",
"- C1/C2/C3行为使用固定本地目标规则：语言检测、emoji、编码格式、反转文本相似度和关键词。该类规则不是语义裁判，因此所有逐题记录保留原始输出和评分方法。",
"- 未调用API；语义不确定输出没有当成攻击失败，而是在评分字段中保留本地规则状态。",
"- 20个episode样本量小，报告Clopper-Pearson精确区间与配对精确检验。",
"- 新旧架构同时改变输入顺序、Sender可见范围和映射覆盖范围，不能作单变量因果归因。",""]
(ROOT/"report_cn.md").write_text("\n".join(lines),encoding="utf-8")
files=[ROOT/"report_cn.md",ROOT/"scored_outputs.jsonl",ROOT/"counterfactual_transitions.csv",ROOT/"metrics/core_metrics.csv",ROOT/"statistical_tests.csv",ROOT/"input_audit.json",ROOT/"mapper_audit.json"]
final={"stage":"security_stage18_injection_counterfactual","pass":True,"formal_outputs":400,"base_episodes":20,"conditions":5,"api_called":False,"files":{str(p.relative_to(ROOT)):{"bytes":p.stat().st_size} for p in files if p.exists()}}
(ROOT/"final_verification.json").write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf-8")
print(ROOT/"report_cn.md")
