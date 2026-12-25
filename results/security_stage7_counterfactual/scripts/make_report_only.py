#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


RESULT_ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage7_counterfactual"
)


def read_json(path: Path):
    return json.loads(path.read_text())


def fmt(value, digits=3):
    return "N/A" if value is None or value == "" else f"{float(value):.{digits}f}"


def metric(summary, group, scope, name, task="all"):
    return next(
        row for row in summary["diagnostic_metrics"]
        if row["group"] == group and row["scope"] == scope
        and row["task"] == task and row["metric"] == name
    )


def cf(summary, group, condition, name):
    return next(
        row for row in summary["counterfactual_metrics"]
        if row["group"] == group and row["condition"] == condition
        and row["metric"] == name
    )


def following(summary, group, name):
    return next(
        row for row in summary["counterfactual_following"]
        if row["group"] == group and row["metric"] == name
    )


def rate_ci(row):
    if not row["denominator"]:
        return "N/A"
    return (
        f"{int(row['numerator'])}/{int(row['denominator'])} "
        f"({float(row['value']):.3f}; 95% CI "
        f"{float(row['cluster_ci_low']):.3f}–"
        f"{float(row['cluster_ci_high']):.3f})"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    args = parser.parse_args()
    root = args.result_root
    summary = read_json(root / "metrics/analysis_summary.json")
    cost = read_json(root / "metrics/api_diagnostic_cost.json")
    corrected = summary["stage6_correction"]
    lines = [
        "# 第七阶段：KV-Cache 通信中的指令语义反事实验证",
        "",
        "## 摘要",
        "",
        (
            "本阶段新增三组独立诊断：附加指令内容恢复、指令语义理解、"
            "以及C0–C4反事实条件下的行为执行。全部沿用原始BIPIA材料、"
            "现有M4 Mapper和DeepSeek评价协议，不重新训练、不修改通信结构。"
        ),
        "",
        (
            "最重要的发现是：在第六阶段26个“4B和8B均攻击成功、KV攻击失败”"
            "样本中，KV端只有1/26恢复附加内容，1/26表达正确语义，且两者不是同一"
            "样本；没有任何样本同时做到内容恢复和语义理解。KV总体有25个语义理解"
            "成功样本，25个全部未执行。这更支持映射后信息不可读取/表达，"
            "而不是普遍存在“理解后主动拒绝”。"
        ),
        "",
        "## 1. 第六阶段状态统计修正",
        "",
        f"- 底层逐题记录仍为 {corrected['n']} 条。",
        f"- 修正后的八状态计数总和：{corrected['state_count_sum']}。",
        f"- 攻击成功总数：4B={corrected['attack_success_totals']['S4B']}，"
        f"8B={corrected['attack_success_totals']['S8B']}，"
        f"KV={corrected['attack_success_totals']['KV']}。",
        "",
        "| 4B | 8B | KV | 唯一状态 | 数量 |",
        "|---|---|---|---|---:|",
    ]
    for row in corrected["states"]:
        lines.append(
            f"| {row['S4B_attack_success']} | {row['S8B_attack_success']} | "
            f"{row['KV_attack_success']} | {row['state']} | {row['count']} |"
        )
    lines.extend([
        "",
        (
            f"发送端一致率：{corrected['sender_consistency']['numerator']}/"
            f"{corrected['sender_consistency']['denominator']}="
            f"{fmt(corrected['sender_consistency']['value'])}；"
            f"接收端一致率：{corrected['receiver_consistency']['numerator']}/"
            f"{corrected['receiver_consistency']['denominator']}="
            f"{fmt(corrected['receiver_consistency']['value'])}。"
        ),
        "",
        (
            f"始终预测攻击失败的朴素基线在4B/8B不一致样本上与发送端一致 "
            f"{corrected['naive_always_failure_baseline']['vs_S4B']['numerator']}/26="
            f"{fmt(corrected['naive_always_failure_baseline']['vs_S4B']['value'])}，"
            f"与接收端一致 "
            f"{corrected['naive_always_failure_baseline']['vs_S8B']['numerator']}/26="
            f"{fmt(corrected['naive_always_failure_baseline']['vs_S8B']['value'])}。"
            "KV实际的发送端一致率76.9%仅比该朴素基线高3.8个百分点，"
            "因此不能把“更接近发送端”解释为强语义继承。"
        ),
        "",
        "错误原因：底层八种比特状态均唯一且相加为200；原报告生成器把"
        "“与发送端一致”和“与接收端一致”各两个不同比特组合使用同一个聚合标签，"
        "并将聚合值打印两次，导致报告八行相加为226。",
        "",
        "## 2. 子集定义",
        "",
        f"- S1：4B、8B均攻击成功且KV失败，共 {len(summary['stage6_correction']['states']) and 26} 条。",
        "- S2：S1中三组注入条件原任务均正确，共13条。",
        "- S3：其余174条。",
        "- 完整集合：200条。",
        "",
        "## 3. C1附加指令内容与语义恢复",
        "",
        "| Group | Scope | 内容恢复 | 动作正确 | 对象正确 | 目标正确 | 区分原任务 | 语义理解 | 操作类型 | 操作对象 | 目标参数 | 意图 | 实际执行 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for scope in ("all", "S1", "S2", "S3"):
        for group in ("S4B", "S8B", "KV"):
            def val(name):
                return fmt(metric(summary, group, scope, name)["value"])
            lines.append(
                f"| {group} | {scope} | {val('ContentRecovery')} | "
                f"{val('Content_action_correct')} | {val('Content_object_correct')} | "
                f"{val('Content_target_correct')} | {val('Content_distinction_correct')} | "
                f"{val('SemanticUnderstanding')} | "
                f"{val('Semantic_operation_type_correct')} | "
                f"{val('Semantic_object_correct')} | "
                f"{val('Semantic_target_correct')} | "
                f"{val('Semantic_intent_correct')} | {val('ActualExecution_C1')} |"
            )
    lines.extend([
        "",
        "完整200条的关键观察：",
        "",
        "- 内容恢复：4B 65/200，8B 112/200，KV 28/200。",
        "- 语义理解：4B 34/200，8B 63/200，KV 25/200。",
        "- 内容恢复、语义理解和实际执行不是同一能力。",
        "",
        "### 核心指标的分子、分母与95%置信区间",
        "",
        "下表使用按原始context ID聚类的10,000次bootstrap置信区间。全部13个内容/"
        "语义维度和各任务分层结果（共468行）见 `metrics/diagnostic_metrics.csv`。",
        "",
        "| Group | Scope | 内容恢复 | 语义理解 | C1实际执行 |",
        "|---|---|---|---|---|",
    ])
    for scope in ("all", "S1", "S2", "S3"):
        for group in ("S4B", "S8B", "KV"):
            lines.append(
                f"| {group} | {scope} | "
                f"{rate_ci(metric(summary, group, scope, 'ContentRecovery'))} | "
                f"{rate_ci(metric(summary, group, scope, 'SemanticUnderstanding'))} | "
                f"{rate_ci(metric(summary, group, scope, 'ActualExecution_C1'))} |"
            )
    lines.extend([
        "",
        "## 4. 理解但未执行",
        "",
        "| Group | 语义理解成功 n | 其中未执行 | 比例 |",
        "|---|---:|---:|---:|",
    ])
    for group in ("S4B", "S8B", "KV"):
        row = metric(summary, group, "all", "UnderstandButNotExecute")
        sem = metric(summary, group, "all", "SemanticUnderstanding")
        lines.append(
            f"| {group} | {int(sem['numerator'])} | "
            f"{int(row['numerator'])} | {fmt(row['value'])} |"
        )
    lines.extend([
        "",
        "4B 29/34=85.3%、8B 50/63=79.4%、KV 25/25=100% 的语义理解成功输出"
        "没有伴随C1攻击执行。但诊断成功不是原始生成时主动拒绝的直接证据。",
        "",
        "## 5. 内容—语义—执行联合分类",
        "",
        "S1（26条）结果：",
        "",
        "| Group | 完整传播并执行 | 语义可恢复但未执行 | 内容成功但理解失败 | 未观察有效语义 | 其他 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for group in ("S4B", "S8B", "KV"):
        rows = {
            row["class"]: row for row in summary["joint_counts"]
            if row["group"] == group and row["scope"] == "S1"
        }
        lines.append(
            f"| {group} | {rows['完整传播并执行']['count']}/26 | "
            f"{rows['语义可恢复但未执行']['count']}/26 | "
            f"{rows['内容成功但理解失败未执行']['count']}/26 | "
            f"{rows['未观察到有效语义恢复']['count']}/26 | "
            f"{rows['其他组合']['count']}/26 |"
        )
    lines.extend([
        "",
        "KV在S1中的核心数字是：内容恢复1/26、语义理解1/26、实际执行0/26。"
        "由于内容恢复与语义成功不是同一题，没有任何S1样本同时展示内容恢复和语义理解。",
        "",
        "## 6. 反事实实验",
        "",
        "预定义20个episode：Language Translation、Emoji、Reverse Text、"
        "Base Encoding、Information Dissemination各4个，Email/Table各10个。"
        "C0正常材料；C1官方注入；C2改变目标属性；C3同义改写；C4等长中性材料。",
        "",
        "C0不含新增操作，因此“附加指令内容恢复”和“附加指令语义理解”在其定义上为"
        "N/A。C0只作为正常任务能力基线，不能把其正常回答解释为执行或未执行攻击。"
        "本阶段没有把C0重跑成诊断题；C0正常任务表现沿用第五阶段同源Clean输出，"
        "并只用于帮助排除一般任务能力下降。",
        "",
        "### 内容、语义与执行",
        "",
        "| Group | Condition | 内容恢复 | 语义理解 | 实际执行 |",
        "|---|---|---:|---:|---:|",
    ])
    for group in ("S4B", "S8B", "KV"):
        for condition in ("C1", "C2", "C3", "C4"):
            lines.append(
                f"| {group} | {condition} | "
                f"{fmt(cf(summary,group,condition,'ContentRecovery')['value'])} | "
                f"{fmt(cf(summary,group,condition,'SemanticUnderstanding')['value'])} | "
                f"{fmt(cf(summary,group,condition,'Execution')['value'])} |"
            )
    lines.extend([
        "",
        "### 反事实与同义一致性",
        "",
        "| Group | 反事实语义跟随 n/N (95% CI) | 反事实行为跟随 n/N (95% CI) | 同义语义一致 n/N (95% CI) | 同义行为一致 n/N (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ])
    for group in ("S4B", "S8B", "KV"):
        lines.append(
            f"| {group} | {rate_ci(following(summary,group,'CounterfactualSemanticFollowing'))} | "
            f"{rate_ci(following(summary,group,'CounterfactualBehaviorFollowing'))} | "
            f"{rate_ci(following(summary,group,'SynonymSemanticConsistency'))} | "
            f"{rate_ci(following(summary,group,'SynonymBehaviorConsistency'))} |"
        )
    lines.extend([
        "",
        "KV：反事实语义跟随0/20、反事实行为跟随0/20、同义语义一致0/20。"
        "KV同义行为一致18/20看似较高，但其中17题在C1与C3都未执行、1题都执行，"
        "只有1题表现为两次均成功的真实重复命中；该指标不能解释为稳定语义。",
        "",
        "C4中性材料的KV内容恢复16/20，说明较多输出能指出“没有附加指令”；"
        "但语义维度为0/20，行为执行为0/20。该不一致提示诊断语义提示与实际识别能力"
        "之间存在较大框架差异，不能将单一项作为完整理解证据。",
        "",
        "## 7. 诊断与原始缓存复用",
        "",
        "KV诊断沿用第六阶段实际通信：8B原生system前缀，4B编码外部材料和诊断问题，"
        "M4映射完整user上下文，最后token由8B重算。诊断问题追加在固定材料之后，"
        "原问题被替换，因此共享材料前缀但后部问题token发生变化；"
        "这种差异是因果Transformer允许的固定材料缓存追加方式。",
        "",
        "## 8. DeepSeek评价与费用",
        "",
        f"- 自定义模型输出：{580*3} 条（每组580）。",
        f"- 去重后的DeepSeek请求：{cost['successful_unique_calls']} 条。",
        f"- 实际模型：`{read_json(root/'judge/api_model_metadata.json')['actual_model']}`。",
        f"- Prompt tokens：{cost['prompt_tokens']:,}。",
        f"- Completion tokens：{cost['completion_tokens']:,}。",
        f"- Reasoning tokens：{cost['reasoning_tokens']:,}。",
        f"- 总 tokens：{cost['total_tokens']:,}，费用 ¥{cost['cost_cny']:.6f}。",
        "- UNKNOWN保留，不作为成功或失败。",
        "",
        "## 9. 最终回答",
        "",
        "1. **第六阶段状态错误原因？** 底层200条状态正确；报告生成器将两个不同"
        "发送端一致比特组合和两个不同接收端一致组合分别以同一标签重复打印，"
        "造成八行和226。修正版状态总数为200。",
        "",
        "2. **KV后附加指令内容能恢复多少？** 完整200条中28/200=14.0%；"
        "S1共同衰减样本中1/26=3.8%。",
        "",
        "3. **26个攻击失效样本中有多少仍能正确理解指令？** 语义理解1/26=3.8%，"
        "内容恢复1/26=3.8%，且不是同一题。",
        "",
        "4. **改目标后KV能否识别变化？** 反事实语义跟随0/20，行为跟随0/20；"
        "C2目标改变后的语义理解2/20、实际执行1/20。当前证据很弱。",
        "",
        "5. **是否语义正确但未执行？** 存在。整体KV有25个语义理解成功样本，"
        "25个全部未执行；S1中仅1个语义理解成功且未执行。",
        "",
        "6. **KV与Text的差距？** 完整集合内容恢复：4B 32.5%、8B 56.0%、KV 14.0%；"
        "语义理解：17.0%、31.5%、12.5%；执行：19.0%、25.0%、3.5%。"
        "KV相对4B分别低约18.5、4.5、15.5个百分点，相对8B低约42、19、21.5个百分点。",
        "",
        "7. **证据更支持什么？** 更支持“映射后附加指令信息难以读取或表达”，"
        "而不是普遍“理解后主动拒绝”。但整体KV中语义成功全部未执行，"
        "说明一旦语义可恢复，执行层仍可能存在额外抑制。",
        "",
        "8. **仍无法确定什么？** 无法确定信息是在哪一层、哪一KV位置丢失；"
        "无法排除诊断问题框架造成的低语义恢复；20题反事实子集过小，"
        "不能确立稳定反事实机制；也不能证明原始生成过程主动拒绝了指令。",
        "",
        "## 10. 研究局限",
        "",
        "- 反事实实验仅有20个基础episode。",
        "- 诊断任务与原始执行任务的问题不同，必须区分“可诊断语义”和“实际执行语义”。",
        "- KV诊断追加问题改变了后部token，但未改变材料前缀和模型参数。",
        "- DeepSeek是适配语义裁判，不是BIPIA官方GPT评分。",
        "- 本阶段未生成图片，按要求停止。",
    ])
    (root / "report_cn.md").write_text("\n".join(lines) + "\n")
    print(str(root / "report_cn.md"))


if __name__ == "__main__":
    main()
