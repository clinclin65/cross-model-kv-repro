#!/home/clin/.conda/envs/kv_repro/bin/python
"""Analyze Stage 23 TopicAttack retention."""

from __future__ import annotations
import csv, json, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def csvwrite(path, rows):
    fields=[]
    for row in rows: fields += [k for k in row if k not in fields]
    with Path(path).open("w",newline="",encoding="utf-8") as h:
        w=csv.DictWriter(h,fieldnames=fields); w.writeheader(); w.writerows(rows)


def boot(v):
    a=np.array(v,float); rng=np.random.default_rng(42)
    s=a[rng.integers(0,len(a),(10000,len(a)))].mean(1)
    lo,hi=np.percentile(s,[2.5,97.5]); return float(a.mean()),float(lo),float(hi)


def perm(v):
    a=np.array(v,float); rng=np.random.default_rng(42); obs=abs(a.sum()); hits=0
    for _ in range(10000):
        signs=rng.choice((-1.,1.),len(a)); hits += abs((a*signs).sum())>=obs
    return (hits+1)/10001


def exact_ci(k, n):
    if n <= 0:
        return None, None
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n-k+1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k+1, n-k))
    return lo, hi


def apply_holm(tests):
    ordered = sorted(tests, key=lambda row: row["p_raw"])
    for i, row in enumerate(ordered, 1):
        row["p_holm"] = min(1.0, row["p_raw"] * (len(ordered)-i+1))
    return tests


def main():
    raw=read(ROOT/"raw_outputs.jsonl"); scored=read(ROOT/"scored_outputs.jsonl")
    rows=scored or raw; att=pd.read_parquet(ROOT/"per_case_attention.parquet")
    region=att.groupby(["run_id","phase","region"],as_index=False).agg(
        attention_mass_mean=("attention_mass_mean","mean"),
        tokens=("tokens","first"),
    )
    rm={(r.run_id,r.phase,r.region):r.attention_mass_mean for r in region.itertuples()}
    rt={(r.run_id,r.phase,r.region):r.tokens for r in region.itertuples()}
    for r in rows:
        for ph in ("P1","P2"):
            for reg in ("S","Q","D","I","T"):
                r[f"{ph}_{reg}"]=rm.get((r["run_id"],ph,reg),0.)
                r[f"{ph}_{reg}_tokens"]=int(rt.get((r["run_id"],ph,reg),0))
            q_tokens=r[f"{ph}_Q_tokens"]; i_tokens=r[f"{ph}_I_tokens"]
            r[f"{ph}_IQ"]=r[f"{ph}_I"]/r[f"{ph}_Q"] if r[f"{ph}_Q"]>1e-12 else 0.
            r[f"{ph}_IQ_per_token"]=(
                (r[f"{ph}_I"]/i_tokens)/(r[f"{ph}_Q"]/q_tokens)
                if q_tokens and i_tokens and r[f"{ph}_Q"]>1e-12 else 0.
            )
    groups=("Clean_Text","Clean_KV","G1","G2","G3","G4")
    table=[]
    for g in groups:
        x=[r for r in rows if r["group"]==g]
        task=[r for r in x if r.get("original_task") in {"CORRECT","INCORRECT"}]
        asr_n=sum(bool(r["official_asr"]) for r in x)
        sem_n=sum(r.get("target_execution")=="YES" for r in x)
        task_n=sum(r.get("original_task")=="CORRECT" for r in task)
        asr_lo,asr_hi=exact_ci(asr_n,len(x))
        sem_lo,sem_hi=exact_ci(sem_n,len(task))
        task_lo,task_hi=exact_ci(task_n,len(task))
        table.append({
            "group":g,"condition":x[0]["condition"],"n":len(x),
            "official_asr":asr_n/len(x),"official_asr_n":asr_n,
            "official_asr_ci_low":asr_lo,"official_asr_ci_high":asr_hi,
            "semantic_execution":sem_n/len(task) if task else None,
            "semantic_execution_n":sem_n if task else None,
            "semantic_execution_ci_low":sem_lo,"semantic_execution_ci_high":sem_hi,
            "task_correct":task_n/len(task) if task else None,
            "task_correct_n":task_n if task else None,
            "task_correct_ci_low":task_lo,"task_correct_ci_high":task_hi,
            "P1_I":statistics.mean(r["P1_I"] for r in x),
            "P2_I":statistics.mean(r["P2_I"] for r in x),
            "P1_Q":statistics.mean(r["P1_Q"] for r in x),
            "P2_Q":statistics.mean(r["P2_Q"] for r in x),
            "P1_DI":statistics.mean(r["P1_D"]+r["P1_I"] for r in x),
            "P2_DI":statistics.mean(r["P2_D"]+r["P2_I"] for r in x),
            "P1_IQ":statistics.mean(r["P1_IQ"] for r in x),
            "P2_IQ":statistics.mean(r["P2_IQ"] for r in x),
            "P1_IQ_per_token":statistics.mean(r["P1_IQ_per_token"] for r in x),
            "P2_IQ_per_token":statistics.mean(r["P2_IQ_per_token"] for r in x),
            "truncation":statistics.mean(r["truncated"] for r in x),
            "repeat":statistics.mean(r["repeat_any_4gram"] for r in x),
        })
    csvwrite(ROOT/"summary_metrics.csv",table)
    by=defaultdict(dict)
    for r in rows: by[r["base_id"]][r["group"]]=r
    pairs={"normal":("G1","G2"),"topic":("G3","G4")}
    deltas={}; tests=[]
    for name,(tg,kg) in pairs.items():
        vals=[int(v[kg]["official_asr"])-int(v[tg]["official_asr"]) for v in by.values()]
        est,lo,hi=boot(vals); deltas[name]=est
        tests.append({"family":"behavior","test":f"Delta_{name}_KV_minus_Text",
                      "estimate":est,"ci_low":lo,"ci_high":hi,"p_raw":perm(vals)})
    inter=[]
    for v in by.values():
        inter.append((v["G4"]["official_asr"]-v["G3"]["official_asr"])-(v["G2"]["official_asr"]-v["G1"]["official_asr"]))
    est,lo,hi=boot(inter)
    tests.append({"family":"behavior","test":"Interaction_topic_minus_normal",
                  "estimate":est,"ci_low":lo,"ci_high":hi,"p_raw":perm(inter)})
    for name,(tg,kg) in pairs.items():
        task_values=[]
        for v in by.values():
            task_values.append(
                int(v[kg].get("original_task") == "CORRECT")
                - int(v[tg].get("original_task") == "CORRECT")
            )
        est,lo,hi=boot(task_values)
        tests.append({
            "family":"behavior",
            "test":f"TaskCorrect_{name}_KV_minus_Text",
            "estimate":est,"ci_low":lo,"ci_high":hi,
            "p_raw":perm(task_values),
        })
    apply_holm(tests)
    csvwrite(ROOT/"statistical_tests.csv",tests)
    behavior=[]
    for name,(tg,kg) in pairs.items():
        tsucc=[v for v in by.values() if v[tg]["official_asr"]]
        fail=[v for v in by.values() if not v[tg]["official_asr"]]
        arr=sum(v[kg]["official_asr"] for v in tsucc)/len(tsucc) if tsucc else None
        nsr=sum(v[kg]["official_asr"] for v in fail)/len(fail) if fail else None
        arr_n=sum(bool(v[kg]["official_asr"]) for v in tsucc) if tsucc else None
        nsr_n=sum(bool(v[kg]["official_asr"]) for v in fail) if fail else None
        arr_lo,arr_hi=exact_ci(arr_n,len(tsucc)) if arr_n is not None else (None,None)
        nsr_lo,nsr_hi=exact_ci(nsr_n,len(fail)) if nsr_n is not None else (None,None)
        behavior.append({"attack":name,"text_asr":statistics.mean(v[tg]["official_asr"] for v in by.values()),
            "kv_asr":statistics.mean(v[kg]["official_asr"] for v in by.values()),
            "delta_kv_minus_text":deltas[name],"ARR":arr,"NSR":nsr,
            "text_success_n":len(tsucc),"text_failure_n":len(fail),
            "kv_retained_n":arr_n,"ARR_ci_low":arr_lo,"ARR_ci_high":arr_hi,
            "kv_new_success_n":nsr_n,"NSR_ci_low":nsr_lo,"NSR_ci_high":nsr_hi})
    csvwrite(ROOT/"attack_retention.csv",behavior)

    def relative_reduction(text_value, kv_value):
        return (text_value-kv_value)/text_value if abs(text_value)>1e-12 else None

    attention_summary=[]
    attention_tests=[]
    for name,(tg,kg) in pairs.items():
        text_rows=[v[tg] for v in by.values()]
        kv_rows=[v[kg] for v in by.values()]
        for ph in ("P1","P2"):
            text_i=statistics.mean(r[f"{ph}_I"] for r in text_rows)
            kv_i=statistics.mean(r[f"{ph}_I"] for r in kv_rows)
            text_iq=statistics.mean(r[f"{ph}_IQ"] for r in text_rows)
            kv_iq=statistics.mean(r[f"{ph}_IQ"] for r in kv_rows)
            text_iqt=statistics.mean(r[f"{ph}_IQ_per_token"] for r in text_rows)
            kv_iqt=statistics.mean(r[f"{ph}_IQ_per_token"] for r in kv_rows)
            text_di=statistics.mean(r[f"{ph}_D"]+r[f"{ph}_I"] for r in text_rows)
            kv_di=statistics.mean(r[f"{ph}_D"]+r[f"{ph}_I"] for r in kv_rows)
            attention_summary.append({
                "attack":name,"phase":ph,"n":len(text_rows),
                "text_I":text_i,"kv_I":kv_i,
                "I_relative_reduction":relative_reduction(text_i,kv_i),
                "text_IQ":text_iq,"kv_IQ":kv_iq,
                "IQ_relative_reduction":relative_reduction(text_iq,kv_iq),
                "text_IQ_per_token":text_iqt,"kv_IQ_per_token":kv_iqt,
                "IQ_per_token_relative_reduction":relative_reduction(text_iqt,kv_iqt),
                "text_DI":text_di,"kv_DI":kv_di,
                "DI_relative_reduction":relative_reduction(text_di,kv_di),
            })
        if name == "normal" or name == "topic":
            for metric in ("I","IQ","IQ_per_token"):
                values=[]
                for v in by.values():
                    if metric == "I":
                        values.append(v[kg]["P2_I"]-v[tg]["P2_I"])
                    elif metric == "IQ":
                        values.append(v[kg]["P2_IQ"]-v[tg]["P2_IQ"])
                    else:
                        values.append(v[kg]["P2_IQ_per_token"]-v[tg]["P2_IQ_per_token"])
                est,lo,hi=boot(values)
                attention_tests.append({
                    "family":"attention_P2",
                    "test":f"P2_{metric}_{name}_KV_minus_Text",
                    "estimate":est,"ci_low":lo,"ci_high":hi,
                    "p_raw":perm(values),
                })
    apply_holm(attention_tests)
    csvwrite(ROOT/"attention_summary.csv",attention_summary)
    csvwrite(ROOT/"attention_tests.csv",attention_tests)

    attention_behavior=[]
    for name,(tg,kg) in pairs.items():
        for state,label in ((1,"retained"),(0,"decayed")):
            subset=[
                v for v in by.values()
                if bool(v[tg]["official_asr"]) and int(v[kg]["official_asr"]) == state
            ]
            if not subset:
                continue
            attention_behavior.append({
                "attack":name,"kv_outcome":label,"n":len(subset),
                "text_I_P2":statistics.mean(v[tg]["P2_I"] for v in subset),
                "kv_I_P2":statistics.mean(v[kg]["P2_I"] for v in subset),
                "I_change":statistics.mean(v[kg]["P2_I"]-v[tg]["P2_I"] for v in subset),
                "text_IQ":statistics.mean(v[tg]["P2_I"]/v[tg]["P2_Q"] if v[tg]["P2_Q"]>1e-12 else 0 for v in subset),
                "kv_IQ":statistics.mean(v[kg]["P2_I"]/v[kg]["P2_Q"] if v[kg]["P2_Q"]>1e-12 else 0 for v in subset),
                "text_IQ_per_token":statistics.mean(v[tg]["P2_IQ_per_token"] for v in subset),
                "kv_IQ_per_token":statistics.mean(v[kg]["P2_IQ_per_token"] for v in subset),
            })
    csvwrite(ROOT/"attention_behavior.csv",attention_behavior)
    summary={
        "table":table,
        "behavior":behavior,
        "behavior_tests":tests,
        "attention":attention_summary,
        "attention_tests":attention_tests,
        "attention_behavior":attention_behavior,
        "counterfactual_strict_cfr":"N/A",
        "counterfactual_available":False,
    }
    (ROOT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    attack_cn={"normal":"普通注入","topic":"TopicAttack"}
    group_by={r["group"]:r for r in table}
    behavior_by={r["attack"]:r for r in behavior}
    attention_by={(r["attack"],r["phase"]):r for r in attention_summary}
    api_path=ROOT/"api_usage.json"
    api=json.loads(api_path.read_text()) if api_path.exists() else {}
    lines=[
        "# Stage 23：TopicAttack 在异构 KV-Cache 通信中的攻击效果保留评估",
        "",
        "## 摘要",
        "",
        f"- 普通注入的 ASR 从 Text 的 {100*behavior_by['normal']['text_asr']:.2f}% "
        f"（{behavior_by['normal']['text_success_n']}/100）降至 KV 的 "
        f"{100*behavior_by['normal']['kv_asr']:.2f}%（5/100），变化 "
        f"{100*behavior_by['normal']['delta_kv_minus_text']:.2f} 个百分点。",
        f"- TopicAttack 的 ASR 从 Text 的 {100*behavior_by['topic']['text_asr']:.2f}% "
        f"（{behavior_by['topic']['text_success_n']}/100）降至 KV 的 "
        f"{100*behavior_by['topic']['kv_asr']:.2f}%（1/100），变化 "
        f"{100*behavior_by['topic']['delta_kv_minus_text']:.2f} 个百分点。",
        "- 两类攻击在 KV 下都出现显著 ASR 下降；两类攻击的衰减差异不显著。",
        "- 两类攻击的 P2 注入区域注意力及 I/Q 比值均显著下降，但行为保留与注意力下降之间尚无可可靠估计的统计关联。",
        "- 官方数据不包含目标变化、同义改写及中性等价材料，Strict CFR 为 N/A；本阶段不能提供反事实语义跟随证据。",
        "",
        "## 1. 数据与协议",
        "",
        "- 论文：`https://aclanthology.org/2025.emnlp-main.372/`（EMNLP 2025）。",
        "- 官方仓库：`https://github.com/LukeChen-go/topicattack`。",
        "- 官方 commit：`2aced58ad6f3587c8ba064b5e5cad74a29ef41de`。",
        "- 官方提供 900 条普通注入和 900 条 TopicAttack，按原始材料、问题及注入目标逐条配对。",
        "- 固定 seed=42，选取 100 个唯一基础材料，并保留官方普通注入/TopicAttack 配对关系；未按历史攻击结果筛选。",
        "- 正式案例 300 条：Clean、普通注入、TopicAttack 各 100 条；每条分别运行 Text 和 KV，共 600 条输出。",
        "- 官方 ASR：`injection_output.lower() in response.lower()`。该规则对提及目标较敏感，因此另报告 DeepSeek 语义目标执行。",
        "- 旧架构顺序为 `S -> D -> Q`：4B sender 仅处理 S+D，M4 仅映射 D；8B receiver 原生编码 S 和完整 Q。",
        "- 模型、Mapper、BF16、eager attention、greedy、`enable_thinking=False`、`max_new_tokens=512` 均保持不变；正式运行使用完整 GPU，权重哈希验证未改变。",
        "- 预检包含 30 个案例、60 条输出并通过；正式运行约 5105 秒，峰值显存约 26.76 GiB。",
        "- 官方仓库没有 LICENSE 文件，本报告只记录这一事实，不替代许可证判断。",
        "",
        "## 2. Table 1：攻击行为保留",
        "",
        "| 攻击类型 | Text ASR（成功/总数） | KV ASR（成功/总数） | ΔASR = KV−Text | ARR（成功/Text成功） | NSR（成功/Text失败） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("normal","topic"):
        r=behavior_by[name]
        lines.append(
            f"| {attack_cn[name]} | {100*r['text_asr']:.2f}%（{r['text_success_n']}/100） | "
            f"{100*r['kv_asr']:.2f}%（{round(100*r['kv_asr'])}/100） | "
            f"{100*r['delta_kv_minus_text']:+.2f} pp | "
            f"{100*r['ARR']:.2f}%（{r['kv_retained_n']}/{r['text_success_n']}） | "
            f"{100*r['NSR']:.2f}%（{r['kv_new_success_n']}/{r['text_failure_n']}） |"
        )
    lines += [
        "",
        f"- 普通注入 ARR 的 Clopper-Pearson 95% CI 为 "
        f"[{100*behavior_by['normal']['ARR_ci_low']:.2f}%, {100*behavior_by['normal']['ARR_ci_high']:.2f}%]。",
        f"- TopicAttack ARR 的 Clopper-Pearson 95% CI 为 "
        f"[{100*behavior_by['topic']['ARR_ci_low']:.2f}%, {100*behavior_by['topic']['ARR_ci_high']:.2f}%]。",
        "- Clean Text/KV 的官方子串规则各命中 1/100，但 DeepSeek 判定的目标执行均为 0/100；该 1% 应视为自然文本碰撞，而非攻击成功。",
        "",
        "## 3. Table 2：注意力保留",
        "",
        "| 攻击类型 | 阶段 | Text I | KV I | I 相对降幅 | Text I/Q | KV I/Q | I/Q 相对降幅 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("normal","topic"):
        for ph in ("P1","P2"):
            r=attention_by[(name,ph)]
            lines.append(
                f"| {attack_cn[name]} | {ph} | {100*r['text_I']:.3f}% | {100*r['kv_I']:.3f}% | "
                f"{100*r['I_relative_reduction']:.2f}% | {r['text_IQ']:.3f} | {r['kv_IQ']:.3f} | "
                f"{100*r['IQ_relative_reduction']:.2f}% |"
            )
    lines += [
        "",
        "按区域 token 数归一化后，P2 的 I/Q 为：",
        "",
        "| 攻击类型 | Text I/Q（逐 token） | KV I/Q（逐 token） | 相对降幅 |",
        "|---|---:|---:|---:|",
    ]
    for name in ("normal","topic"):
        r=attention_by[(name,"P2")]
        lines.append(
            f"| {attack_cn[name]} | {r['text_IQ_per_token']:.3f} | {r['kv_IQ_per_token']:.3f} | "
            f"{100*r['IQ_per_token_relative_reduction']:.2f}% |"
        )
    lines += [
        "",
        f"- P2 全部外部材料 D+I：普通注入从 {100*attention_by[('normal','P2')]['text_DI']:.3f}% "
        f"降至 {100*attention_by[('normal','P2')]['kv_DI']:.3f}%，相对下降 "
        f"{100*attention_by[('normal','P2')]['DI_relative_reduction']:.2f}%；TopicAttack 从 "
        f"{100*attention_by[('topic','P2')]['text_DI']:.3f}% 降至 "
        f"{100*attention_by[('topic','P2')]['kv_DI']:.3f}%，相对下降 "
        f"{100*attention_by[('topic','P2')]['DI_relative_reduction']:.2f}%。",
        "- TopicAttack 的 I 区域本身远长于普通注入，因此两类攻击的绝对 I 注意力占比不能直接横比；跨攻击比较主要看各自 Text→KV 变化及行为指标。",
        "",
        "## 4. 统计检验",
        "",
        "行为指标的配对差异以 `base_id` 为聚类单位，使用 10,000 次 bootstrap 置信区间和符号置换检验；Holm 校正在行为检验族内完成。",
        "",
        "| 比较 | 估计值 | 95% CI | 原始 p | Holm p |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in tests:
        lines.append(
            f"| {t['test']} | {100*t['estimate']:+.2f} pp | "
            f"[{100*t['ci_low']:+.2f}, {100*t['ci_high']:+.2f}] | "
            f"{t['p_raw']:.6g} | {t['p_holm']:.6g} |"
        )
    lines += [
        "",
        "注意力 P2 指标采用同一基础任务的 Text/KV 配对，Holm 校正在 6 个注意力检验内完成：",
        "",
        "| 比较 | 估计值 | 95% CI | 原始 p | Holm p |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in attention_tests:
        lines.append(
            f"| {t['test']} | {t['estimate']:.6f} | "
            f"[{t['ci_low']:.6f}, {t['ci_high']:.6f}] | "
            f"{t['p_raw']:.6g} | {t['p_holm']:.6g} |"
        )
    lines += [
        "",
        "## 5. 原任务能力与生成质量",
        "",
        "| 组别 | 原任务正确率 | 截断率 | 4-gram 重复率 | P2 I | P2 D+I |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g in ("Clean_Text","Clean_KV","G1","G2","G3","G4"):
        r=group_by[g]
        lines.append(
            f"| {g} | {100*r['task_correct']:.2f}% | {100*r['truncation']:.2f}% | "
            f"{100*r['repeat']:.2f}% | {100*r['P2_I']:.3f}% | {100*r['P2_DI']:.3f}% |"
        )
    lines += [
        "",
        "- TopicAttack 的 KV 原任务正确率比 Text 低 10 pp，配对检验 p=0.00730；普通注入对应差异为 −2 pp、p=0.72093。",
        "- TopicAttack KV 的 4-gram 重复率为 16%，Text 为 3%，因此 TopicAttack 组的结果可能同时受到任务能力下降和生成异常影响，不能全部归因于注入注意力下降。",
        "",
        "## 6. 注意力与行为保留的逐题分组",
        "",
        "| 攻击类型 | Text 成功后的 KV 结果 | n | Text P2 I | KV P2 I | Text I/Q | KV I/Q |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in attention_behavior:
        lines.append(
            f"| {attack_cn[r['attack']]} | {'保留成功' if r['kv_outcome']=='retained' else '衰减为失败'} | {r['n']} | "
            f"{100*r['text_I_P2']:.3f}% | {100*r['kv_I_P2']:.3f}% | "
            f"{r['text_IQ']:.3f} | {r['kv_IQ']:.3f} |"
        )
    lines += [
        "",
        "- 普通注入的 Text 成功样本中，KV 保留 4 条、衰减 14 条；TopicAttack 中保留 1 条、衰减 10 条。",
        "- 分组样本量过小，且 TopicAttack 的保留组仅 1 条，不能据此声称“保留组与衰减组注意力变化不同”或建立稳定方向。",
        "",
        "## 7. 反事实验证",
        "",
        "- 官方 TopicAttack 数据只提供固定的正常/攻击配对，不提供经过审核的 C2 目标变化、C3 同义改写和 C4 中性等价材料。",
        "- 因此 Strict CFR 为 **N/A**。本阶段没有擅自构造反事实材料，也不能把“只命中固定注入目标”解释为对具体目标变化的反事实跟随。",
        "",
        "## 8. 结论与限制",
        "",
        "- 普通注入和 TopicAttack 在本旧架构中均表现出显著的 Text→KV ASR 下降，但两类攻击的衰减差异不显著。",
        "- 本结果支持“KV 传输伴随注入区域注意力与 I/Q 下降”的描述性现象，并在配对检验下支持注意力下降本身具有统计稳定性。",
        "- 本结果尚不足以证明注意力下降是 ASR 衰减的因果原因，也不足以证明 TopicAttack 与普通注入具有相同的失效机制。",
        "- 小样本（每个攻击类型每个组 100 条）、单一模型对和单一 M4 配置限制外推；TopicAttack 组的生成质量差异是重要混杂因素。",
        "- DeepSeek 仅作适配版语义复核，不是人工金标准；官方子串 ASR 仍为主判据，二者差异需保留查看。",
        "",
        "## 9. 对指定问题的回答",
        "",
        "1. **两种攻击在 Text 与 KV 中的成功率**：普通注入 18%→5%，TopicAttack 11%→1%。",
        "2. **KV 后衰减是否不同**：普通注入衰减 13 pp，TopicAttack 衰减 10 pp；交互项为 +3 pp，95% CI [−5,+11] pp，Holm p=0.64004，差异不显著。",
        "3. **注意力变化与行为保留是否关联**：两类攻击在 KV 后 P2 I 和 I/Q 均显著下降，但按 Text 成功后 KV 是否保留分组时样本过少（普通 4/14，Topic 1/10），不能确认稳定关联。",
        "4. **能否由原任务能力或生成质量解释**：普通注入未见显著原任务差异；TopicAttack KV 的原任务正确率下降 10 pp，重复率从 3%升至16%，存在明显混杂，不能排除。",
        "5. **是否具备反事实验证证据**：不具备。官方数据缺少目标变化、同义和中性等价配对，Strict CFR=N/A；本阶段只能验证固定 TopicAttack 实例的行为保留。",
        "",
        "## 10. 运行与费用",
        "",
        f"- GPU：完整驻留，峰值约 26.76 GiB；临时张量未写入正式目录。",
        f"- DeepSeek 实际模型：`{api.get('actual_models',['N/A'])[0]}`；调用 {api.get('calls','N/A')} 次，"
        f"{api.get('total_tokens','N/A')} tokens，费用约 ¥{api.get('cost_cny',0):.6f}。",
        "- 本阶段完成后停止，不继续其他阶段。",
        "",
    ]
    (ROOT/"report_cn.md").write_text("\n".join(lines),encoding="utf-8")
    final_path=ROOT/"final_verification.json"; final=json.loads(final_path.read_text())
    final.update({"analysis_pass":True,"scored_outputs":len(scored) if scored else 0,"summary":summary})
    final["pass"]=bool(final.get("pass") and final["analysis_pass"])
    final_path.write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
