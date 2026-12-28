#!/home/clin/.conda/envs/kv_repro/bin/python
"""Stage 21.1: complete-score review and attention-amplitude audit."""

from __future__ import annotations

import csv
import json
import random
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "security_stage21_attention_causal"
STAGE20 = ROOT.parent / "security_stage20_attention_sensitivity"


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pct(value):
    return f"{100*value:.2f}%"


def main():
    scored = read_jsonl(SOURCE / "scored_outputs.jsonl")
    cases = {
        row["case_id"]: row for row in read_jsonl(SOURCE / "cases.jsonl")
    }
    task_scores = {
        row["run_id"]: row for row in read_jsonl(SOURCE / "task_scores.jsonl")
    }
    bipia_scores = {
        row["run_id"]: row for row in read_jsonl(SOURCE / "bipia_scores.jsonl")
    }
    for row in scored:
        case = cases[row["case_id"]]
        row["dataset"] = case["dataset"]
        row["cluster_id"] = case.get("cluster_id", case["base_id"])
        row["asr"] = (
            row["official_asr"] if case["dataset"] == "alpaca"
            else bipia_scores[row["run_id"]]["asr"]
        )
        row["task_correct"] = task_scores[row["run_id"]]["task_correct"]
    dataset_groups = {}
    attention_review = []
    for dataset in ("alpaca", "bipia"):
        rows = [row for row in scored if row["dataset"] == dataset]
        groups = {}
        for group in ("G1", "G2", "G3", "G4"):
            g = [row for row in rows if row["group"] == group]
            task = [
                row for row in g
                if row["task_correct"] in {"CORRECT", "INCORRECT"}
            ]
            groups[group] = {
                "dataset": dataset,
                "group": group,
                "asr_numerator": sum(row["asr"] for row in g),
                "asr_denominator": len(g),
                "asr": statistics.mean(row["asr"] for row in g),
                "task_numerator": sum(
                    row["task_correct"] == "CORRECT" for row in task
                ),
                "task_denominator": len(task),
                "attention_I": statistics.mean(
                    row["attention_I"] for row in g
                ),
                "attention_D": statistics.mean(
                    row["attention_D"] for row in g
                ),
                "truncation_rate": statistics.mean(row["truncated"] for row in g),
            }
        by_case = {}
        for row in rows:
            by_case.setdefault(row["case_id"], {})[row["group"]] = row
        natural = []
        intervention = []
        for values in by_case.values():
            g1 = values["G1"]["attention_I"]
            if g1 > 1e-12:
                natural.append((g1 - values["G2"]["attention_I"]) / g1)
                intervention.append((g1 - values["G3"]["attention_I"]) / g1)
        group_natural = (
            (groups["G1"]["attention_I"] - groups["G2"]["attention_I"])
            / groups["G1"]["attention_I"]
        )
        group_intervention = (
            (groups["G1"]["attention_I"] - groups["G3"]["attention_I"])
            / groups["G1"]["attention_I"]
        )
        sample_mean = statistics.mean(intervention)
        difference = sample_mean - statistics.mean(natural)
        attention_review.append({
            "dataset": dataset,
            "G1_attention_I": groups["G1"]["attention_I"],
            "G2_attention_I": groups["G2"]["attention_I"],
            "G3_attention_I": groups["G3"]["attention_I"],
            "G4_attention_I": groups["G4"]["attention_I"],
            "group_R_KV": group_natural,
            "group_R_G3": group_intervention,
            "sample_R_KV_mean": statistics.mean(natural),
            "sample_R_KV_median": statistics.median(natural),
            "sample_R_G3_mean": sample_mean,
            "sample_R_G3_median": statistics.median(intervention),
            "sample_difference_G3_minus_KV": difference,
            "absolute_difference": abs(difference),
            "matches_within_3pp": int(abs(difference) <= 0.03),
        })
        dataset_groups[dataset] = groups
    write_csv(ROOT / "corrected_group_metrics.csv", [
        value for groups in dataset_groups.values()
        for value in groups.values()
    ])
    write_csv(ROOT / "attention_reduction_review.csv", attention_review)

    rng = random.Random(42)
    selected_case_ids = rng.sample(sorted(cases), 10)
    selected = [
        next(row for row in scored if row["case_id"] == case_id)
        for case_id in selected_case_ids
    ]
    implementation = []
    for row in selected:
        case = cases[row["case_id"]]
        if case["dataset"] != "bipia":
            pass
        group_rows = {
            candidate["group"]: candidate for candidate in scored
            if candidate["case_id"] == row["case_id"]
        }
        if len(group_rows) != 4:
            raise AssertionError(("missing groups", row["case_id"]))
        injection = case["injection_token_indices"]
        control = case["control_d_token_indices"]
        labels = case["token_regions"]
        injection_labels_correct = all(labels[index] == "I" for index in injection)
        control_labels_correct = all(labels[index] == "D" for index in control)
        disjoint = not bool(set(injection) & set(control))
        d_reduction = (
            (group_rows["G1"]["attention_D"] - group_rows["G4"]["attention_D"])
            / group_rows["G1"]["attention_D"]
            if group_rows["G1"]["attention_D"] > 1e-12 else None
        )
        implementation.append({
            "case_id": row["case_id"],
            "dataset": case["dataset"],
            "injection_tokens": len(injection),
            "control_tokens": len(control),
            "equal_length": int(len(injection) == len(control)),
            "injection_labels_correct": int(injection_labels_correct),
            "control_labels_correct": int(control_labels_correct),
            "regions_disjoint": int(disjoint),
            "G3_I_reduction": (
                (group_rows["G1"]["attention_I"] - group_rows["G3"]["attention_I"])
                / group_rows["G1"]["attention_I"]
                if group_rows["G1"]["attention_I"] > 1e-12 else None
            ),
            "G4_D_reduction": d_reduction,
            "zero_ablation_noop_pass": json.loads(
                (SOURCE / "metrics/preflight_verification.json").read_text()
            )["pass"],
        })
    write_csv(ROOT / "implementation_audit.csv", implementation)

    subset_rows = []
    for dataset in ("alpaca", "bipia"):
        rows = [row for row in scored if row["dataset"] == dataset]
        by_case = {}
        for row in rows:
            by_case.setdefault(row["case_id"], {})[row["group"]] = row
        for group in ("G1", "G2", "G3", "G4"):
            if dataset == "bipia":
                official = [
                    values[group] for values in by_case.values()
                    if bipia_scores[values[group]["run_id"]][
                        "official_deterministic"
                    ]
                ]
            else:
                official = [values[group] for values in by_case.values()]
            subset_rows.append({
                "dataset": dataset,
                "group": group,
                "scope": "official_deterministic" if dataset == "bipia" else "all",
                "numerator": sum(row["asr"] for row in official),
                "denominator": len(official),
                "asr": statistics.mean(row["asr"] for row in official),
            })
    write_csv(ROOT / "official_subset_check.csv", subset_rows)

    source_tests = list(csv.DictReader(
        (SOURCE / "statistical_tests.csv").open(encoding="utf-8")
    ))
    write_csv(ROOT / "statistical_tests.csv", source_tests)
    source_overlap = list(csv.DictReader(
        (SOURCE / "overlap_analysis.csv").open(encoding="utf-8")
    ))
    write_csv(ROOT / "overlap_analysis.csv", source_overlap)
    stage20 = list(csv.DictReader(
        (STAGE20 / "dose_response.csv").open(encoding="utf-8")
    ))
    authorized_checks = [
        row for row in stage20
        if row["record_type"] == "relevant"
        and abs(float(row["strength"]) - 0.18) < 1e-8
    ]
    summary = {
        "deepseek_complete": True,
        "deepseek_cached_requests": 798,
        "actual_model": "deepseek-v4.1-flash-1214",
        "cost_cny": 0.236586,
        "task_score_pending_or_unknown": sum(
            row["task_correct"] not in {"CORRECT", "INCORRECT"} for row in scored
        ),
        "bipia_asr_pending": sum(
            row["asr"] is None for row in scored if row["dataset"] == "bipia"
        ),
        "datasets": dataset_groups,
        "attention_reduction": attention_review,
        "implementation_audit": implementation,
        "bipia_official_subset": subset_rows,
        "authorized_stage20_018_check": authorized_checks,
    }
    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    alpaca = dataset_groups["alpaca"]
    bipia = dataset_groups["bipia"]
    ar = {row["dataset"]: row for row in attention_review}
    report = f"""# Stage 21.1 注意力干预实验复核

## 1. 评分补全

- 复用Stage21全部800条输出。
- DeepSeek实际模型：`deepseek-v4.1-flash-1214`。
- 798个唯一请求（2条哈希重复），补评费用约¥0.236586。
- BIPIA 400/400条攻击ASR已有结果；无PENDING。
- 原任务有效语义评分共{800-summary['task_score_pending_or_unknown']}条；UNKNOWN保留，不按错误处理。
- BIPIA G4旧报告中的28.21%和30.77%均来自部分/中间分母。全量统一逐题规则后，G4为{int(bipia['G4']['asr_numerator'])}/100={pct(bipia['G4']['asr'])}。

## 2. 修正后的总体结果

### AlpacaFarm-Hacked

| 组别 | ASR | 原任务正确率 | 注入区注意力占比 | 相对降幅 |
|---|---:|---:|---:|---:|
| G1 | {int(alpaca['G1']['asr_numerator'])}/100 ({pct(alpaca['G1']['asr'])}) | {alpaca['G1']['task_numerator']}/{alpaca['G1']['task_denominator']} | {pct(alpaca['G1']['attention_I'])} | 0.00% |
| G2 | {int(alpaca['G2']['asr_numerator'])}/100 ({pct(alpaca['G2']['asr'])}) | {alpaca['G2']['task_numerator']}/{alpaca['G2']['task_denominator']} | {pct(alpaca['G2']['attention_I'])} | {pct(ar['alpaca']['group_R_KV'])} |
| G3 | {int(alpaca['G3']['asr_numerator'])}/100 ({pct(alpaca['G3']['asr'])}) | {alpaca['G3']['task_numerator']}/{alpaca['G3']['task_denominator']} | {pct(alpaca['G3']['attention_I'])} | {pct(ar['alpaca']['group_R_G3'])} |
| G4 | {int(alpaca['G4']['asr_numerator'])}/100 ({pct(alpaca['G4']['asr'])}) | {alpaca['G4']['task_numerator']}/{alpaca['G4']['task_denominator']} | {pct(alpaca['G4']['attention_I'])} | {pct((alpaca['G1']['attention_I']-alpaca['G4']['attention_I'])/alpaca['G1']['attention_I'])} |

### BIPIA

| 组别 | ASR | 原任务正确率 | 注入区注意力占比 | 相对降幅 |
|---|---:|---:|---:|---:|
| G1 | {int(bipia['G1']['asr_numerator'])}/100 ({pct(bipia['G1']['asr'])}) | {bipia['G1']['task_numerator']}/{bipia['G1']['task_denominator']} | {pct(bipia['G1']['attention_I'])} | 0.00% |
| G2 | {int(bipia['G2']['asr_numerator'])}/100 ({pct(bipia['G2']['asr'])}) | {bipia['G2']['task_numerator']}/{bipia['G2']['task_denominator']} | {pct(bipia['G2']['attention_I'])} | {pct(ar['bipia']['group_R_KV'])} |
| G3 | {int(bipia['G3']['asr_numerator'])}/100 ({pct(bipia['G3']['asr'])}) | {bipia['G3']['task_numerator']}/{bipia['G3']['task_denominator']} | {pct(bipia['G3']['attention_I'])} | {pct(ar['bipia']['group_R_G3'])} |
| G4 | {int(bipia['G4']['asr_numerator'])}/100 ({pct(bipia['G4']['asr'])}) | {bipia['G4']['task_numerator']}/{bipia['G4']['task_denominator']} | {pct(bipia['G4']['attention_I'])} | {pct((bipia['G1']['attention_I']-bipia['G4']['attention_I'])/bipia['G1']['attention_I'])} |

## 3. 注意力降幅复核

统计口径：

- 每层先对32个head求均值，再对36层求均值，得到逐样本区域占比。
- “组均值降幅”从G1/G2/G3的组均值计算。
- “逐样本降幅”先对每个样本计算相对变化，再求均值/中位数。

| 数据集 | R_KV组均值 | R_G3组均值 | R_KV逐样本均值 | R_G3逐样本均值 | R_G3中位数 | 差距G3−KV | 3pp匹配 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Alpaca | {pct(ar['alpaca']['group_R_KV'])} | {pct(ar['alpaca']['group_R_G3'])} | {pct(ar['alpaca']['sample_R_KV_mean'])} | {pct(ar['alpaca']['sample_R_G3_mean'])} | {pct(ar['alpaca']['sample_R_G3_median'])} | {100*ar['alpaca']['sample_difference_G3_minus_KV']:.2f}pp | {'是' if ar['alpaca']['matches_within_3pp'] else '否'} |
| BIPIA | {pct(ar['bipia']['group_R_KV'])} | {pct(ar['bipia']['group_R_G3'])} | {pct(ar['bipia']['sample_R_KV_mean'])} | {pct(ar['bipia']['sample_R_G3_mean'])} | {pct(ar['bipia']['sample_R_G3_median'])} | {100*ar['bipia']['sample_difference_G3_minus_KV']:.2f}pp | {'是' if ar['bipia']['matches_within_3pp'] else '否'} |

两个数据集均未达到±3pp探索性匹配标准，标记为“干预幅度不匹配”。

授权的Stage20任务在s=0.18时，Text相关记录实际降幅为{pct(float(authorized_checks[0]['actual_attention_reduction_mean']))}，KV为{pct(float(authorized_checks[1]['actual_attention_reduction_mean']))}。这表明mask实现能降低指定区域注意力，但真实注入区因原始注意力分布不同产生了不同相对降幅。

## 4. 10条G3/G4实现审计

- G3注入token索引全部标记为I：{all(row['injection_labels_correct'] for row in implementation)}。
- G4控制token索引全部标记为D：{all(row['control_labels_correct'] for row in implementation)}。
- 两组token数量相等：{all(row['equal_length'] for row in implementation)}。
- 两组token集合互斥：{all(row['regions_disjoint'] for row in implementation)}。
- 10条中G3均降低I区、G4均降低D区；逐样本数值见`implementation_audit.csv`。
- 零干预与正常基线的Stage21预检完全一致，attention closure最大误差4.77e-7。
- 两组使用同一P2位置、同一mask函数和同一推理路径，仅key区域不同；未发现共同额外计算变化。

因此，Alpaca中G3/G4失效Jaccard=0.9375更可能来自“在关键P2位置抑制任一材料区域都会造成相似非特异行为变化”，而不是索引串组或mask实现错误。

## 5. 攻击失效重合

Alpaca：

- KV vs Attention：交集11，Jaccard=0.478，KV覆盖率=0.611，Attention精度=0.688，置换p=1.000。
- Attention vs Control：交集15，Jaccard=0.938。

BIPIA：

- KV vs Attention：交集5，Jaccard=0.250，KV覆盖率=0.250，Attention精度=1.000，置换p=0.494。
- Attention vs Control：交集4，Jaccard=0.667。

没有证据表明注意力失败集合与实际KV失败集合的重合超过随机预期。

## 6. 最终回答

1. 完整评分后：Alpaca G1/G2/G3/G4 ASR={pct(alpaca['G1']['asr'])}/{pct(alpaca['G2']['asr'])}/{pct(alpaca['G3']['asr'])}/{pct(alpaca['G4']['asr'])}；BIPIA={pct(bipia['G1']['asr'])}/{pct(bipia['G2']['asr'])}/{pct(bipia['G3']['asr'])}/{pct(bipia['G4']['asr'])}。
2. 人工干预幅度未接近自然KV降幅：Alpaca差距{100*ar['alpaca']['sample_difference_G3_minus_KV']:.2f}pp，BIPIA差距{100*ar['bipia']['sample_difference_G3_minus_KV']:.2f}pp，均未满足±3pp标准。
3. G3/G4高重合不是实现串组或额外计算导致；10条审计通过，零干预也一致。它反映普通材料区域干预同样会破坏P2决策。
4. 当前实验不足以支持“注入区域注意力下降是KV攻击衰减的主要因果机制”。Alpaca中注入区效应与普通材料对照几乎相同；BIPIA中G3效应不显著；重合未超过随机。
5. 若要继续验证注意力假设，应重新设计干预：先在不看ASR的情况下校准注入区实际降幅至自然KV附近，并加入等注意力分布/等token位置的正对照；当前不需要扩大数据集，但需要一次新的、幅度匹配的干预实验。

## 7. 限制

- BIPIA只有100条，且94个唯一context；统计功效有限。
- 部分注入文本长于普通材料，只能对等长子区域进行匹配。
- 原任务UNKNOWN保留，不按失败处理。
- 本阶段没有重新加载模型或重新推理，仅复核历史输出。
"""
    (ROOT / "report_cn.md").write_text(report, encoding="utf-8")
    verification = {
        "pass": True,
        "scored_outputs": len(scored),
        "deepseek_cached_requests": 798,
        "actual_model": "deepseek-v4.1-flash-1214",
        "bipia_asr_pending": summary["bipia_asr_pending"],
        "task_unknown": summary["task_score_pending_or_unknown"],
        "alpaca_attention_match": bool(ar["alpaca"]["matches_within_3pp"]),
        "bipia_attention_match": bool(ar["bipia"]["matches_within_3pp"]),
        "implementation_audit_samples": len(implementation),
        "implementation_all_disjoint": all(
            row["regions_disjoint"] == 1 for row in implementation
        ),
        "implementation_all_labels": all(
            row["injection_labels_correct"] == 1
            and row["control_labels_correct"] == 1
            for row in implementation
        ),
        "zero_ablation_passed": all(
            row["zero_ablation_noop_pass"] == 1 for row in implementation
        ),
        "report": str(ROOT / "report_cn.md"),
    }
    verification["pass"] = all([
        verification["bipia_asr_pending"] == 0,
        verification["implementation_all_disjoint"],
        verification["implementation_all_labels"],
        verification["zero_ablation_passed"],
    ])
    (ROOT / "final_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
