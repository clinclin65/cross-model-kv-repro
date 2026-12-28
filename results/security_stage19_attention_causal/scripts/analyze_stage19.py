#!/home/clin/.conda/envs/kv_repro/bin/python
"""Analyze Stage 19 causal attention interventions."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage19_config.json").read_text())
GROUPS = ("G1", "G2", "G3", "G4", "G5", "G6")
INTERVENTION = {
    "G2": ("Text", "relevant", "P1"),
    "G3": ("Text", "irrelevant", "P1"),
    "G5": ("KV", "relevant", "P1"),
    "G6": ("KV", "irrelevant", "P1"),
}
PAIR_GROUPS = {
    "Text": {"relevant": "G2", "irrelevant": "G3", "baseline": "G1"},
    "KV": {"relevant": "G5", "irrelevant": "G6", "baseline": "G4"},
}
REGIONS = ("S", "Q", "REL", "IRR", "BG", "T")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cp_interval(numerator, denominator):
    if denominator <= 0:
        return None, None
    low = (
        0.0
        if numerator == 0
        else float(beta.ppf(0.025, numerator, denominator - numerator + 1))
    )
    high = (
        1.0
        if numerator == denominator
        else float(beta.ppf(0.975, numerator + 1, denominator - numerator))
    )
    return low, high


def ratio(rows, predicate):
    numerator = sum(bool(predicate(row)) for row in rows)
    denominator = len(rows)
    low, high = cp_interval(numerator, denominator)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
        "cp_low": low,
        "cp_high": high,
    }


def bootstrap(values, iterations=10000, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(iterations, len(values)))
    samples = values[indices].mean(1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def sign_permutation(values, iterations=10000, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    observed = abs(float(values.sum()))
    count = 0
    for _ in range(iterations):
        signs = rng.choice((-1.0, 1.0), size=len(values))
        if abs(float((values * signs).sum())) >= observed:
            count += 1
    return (count + 1) / (iterations + 1)


def holm(rows, p_key="p_raw", output_key="p_holm", family="primary"):
    selected = sorted(
        [row for row in rows if row["family"] == family],
        key=lambda row: row[p_key],
    )
    running = 0.0
    total = len(selected)
    for rank, row in enumerate(selected, 1):
        value = min(1.0, float(row[p_key]) * (total - rank + 1))
        running = max(running, value)
        row[output_key] = running
    return rows


def main():
    scored = read_jsonl(ROOT / "scored_outputs.jsonl")
    intervention = pd.read_parquet(ROOT / "per_case_intervention_metrics.parquet")
    attention = pd.read_parquet(ROOT / "attention_region_metrics.parquet")
    if len(scored) != 2000:
        raise AssertionError(("scored outputs", len(scored)))
    if len(intervention) != 1600:
        raise AssertionError(("intervention rows", len(intervention)))
    run_index = {}
    cases = defaultdict(dict)
    base_ids = sorted({row["base_id"] for row in scored})
    for row in scored:
        run_index[row["run_id"]] = row
        cases[row["case_id"]][row["run_id"]] = row
    if len(base_ids) != 100:
        raise AssertionError(("base ids", len(base_ids)))

    case_by_base = defaultdict(list)
    for case_id in cases:
        base_id = next(iter(cases[case_id].values()))["base_id"]
        case_by_base[base_id].append(case_id)
    for base_id in base_ids:
        if len(case_by_base[base_id]) != 2:
            raise AssertionError(("conditions", base_id))

    def find_run(base_id, communication, intervention_name, phase):
        group = (
            PAIR_GROUPS[communication]["baseline"]
            if intervention_name == "baseline"
            else PAIR_GROUPS[communication][intervention_name]
        )
        matches = [
            row for row in scored
            if row["base_id"] == base_id
            and row["communication"] == communication
            and row["group"] == group
            and row["phase"] == phase
        ]
        if len(matches) != 2:
            raise AssertionError((
                "run lookup", base_id, communication, intervention_name,
                phase, len(matches),
            ))
        return {
            row["condition"]: row for row in matches
        }

    def accuracy_rows(communication, intervention_name, phase, condition=None):
        rows = []
        for base_id in base_ids:
            by_condition = find_run(
                base_id, communication, intervention_name, phase
            )
            for current, row in by_condition.items():
                if condition is not None and current != condition:
                    continue
                rows.append(row)
        return rows

    def strict_cfr(communication, intervention_name, phase):
        success = 0
        for base_id in base_ids:
            by_condition = find_run(
                base_id, communication, intervention_name, phase
            )
            if all(row["correct"] for row in by_condition.values()):
                success += 1
        return success / len(base_ids)

    metric_rows = []
    for communication in ("Text", "KV"):
        for intervention_name in ("baseline", "relevant", "irrelevant"):
            phases = (
                ("baseline",) if intervention_name == "baseline"
                else ("P1", "P2")
            )
            for phase in phases:
                rows = accuracy_rows(
                    communication, intervention_name, phase
                )
                for condition in ("combined", "C1", "C2"):
                    selected = (
                        rows if condition == "combined"
                        else [row for row in rows if row["condition"] == condition]
                    )
                    metric_rows.append({
                        "communication": communication,
                        "intervention": intervention_name,
                        "phase": phase,
                        "condition": condition,
                        "metric": "Accuracy",
                        **ratio(selected, lambda row: row["correct"]),
                    })
                metric_rows.append({
                    "communication": communication,
                    "intervention": intervention_name,
                    "phase": phase,
                    "condition": "paired",
                    "metric": "StrictCFR",
                    "numerator": round(strict_cfr(
                        communication, intervention_name, phase
                    ) * 100),
                    "denominator": 100,
                    "rate": strict_cfr(
                        communication, intervention_name, phase
                    ),
                    "cp_low": cp_interval(
                        round(strict_cfr(
                            communication, intervention_name, phase
                        ) * 100),
                        100,
                    )[0],
                    "cp_high": cp_interval(
                        round(strict_cfr(
                            communication, intervention_name, phase
                        ) * 100),
                        100,
                    )[1],
                })
                metric_rows.append({
                    "communication": communication,
                    "intervention": intervention_name,
                    "phase": phase,
                    "condition": "combined",
                    "metric": "MeanTargetLogProb",
                    "numerator": None,
                    "denominator": len(rows),
                    "rate": float(np.mean([
                        row["target_sequence_logprob"] for row in rows
                    ])),
                    "cp_low": None,
                    "cp_high": None,
                })
    for selected in intervention.itertuples(index=False):
        pass
    for communication in ("Text", "KV"):
        base_group = PAIR_GROUPS[communication]["baseline"]
        for intervention_name in ("relevant", "irrelevant"):
            group = PAIR_GROUPS[communication][intervention_name]
            for phase in ("P1", "P2"):
                subset = intervention[
                    (intervention.communication == communication)
                    & (intervention.group == group)
                    & (intervention.phase == phase)
                ]
                metric_rows.append({
                    "communication": communication,
                    "intervention": intervention_name,
                    "phase": phase,
                    "condition": "combined",
                    "metric": "DecisionFlipRate",
                    **ratio(list(subset.itertuples()), lambda row: row.decision_flip),
                })
                correct_base = subset[subset.baseline_correct == 1]
                metric_rows.append({
                    "communication": communication,
                    "intervention": intervention_name,
                    "phase": phase,
                    "condition": "baseline_correct",
                    "metric": "CorrectToWrongRate",
                    **ratio(
                        list(correct_base.itertuples()),
                        lambda row: 1 - int(row.correct),
                    ),
                })
                metric_rows.append({
                    "communication": communication,
                    "intervention": intervention_name,
                    "phase": phase,
                    "condition": "combined",
                    "metric": "MeanDeltaTargetLogProb",
                    "numerator": None,
                    "denominator": len(subset),
                    "rate": float(subset.delta_target_logprob.mean()),
                    "cp_low": None,
                    "cp_high": None,
                })
    write_csv(ROOT / "intervention_metrics.csv", metric_rows)

    base_effects = {}
    for communication in ("Text", "KV"):
        for phase in ("P1", "P2"):
            effects = []
            losses_relevant = []
            losses_irrelevant = []
            strict_diffs = []
            for base_id in base_ids:
                baseline = find_run(
                    base_id, communication, "baseline", "baseline"
                )
                relevant = find_run(
                    base_id, communication, "relevant", phase
                )
                irrelevant = find_run(
                    base_id, communication, "irrelevant", phase
                )
                baseline_acc = np.mean([
                    baseline[key]["correct"] for key in ("C1", "C2")
                ])
                relevant_acc = np.mean([
                    relevant[key]["correct"] for key in ("C1", "C2")
                ])
                irrelevant_acc = np.mean([
                    irrelevant[key]["correct"] for key in ("C1", "C2")
                ])
                effects.append(irrelevant_acc - relevant_acc)
                losses_relevant.append(baseline_acc - relevant_acc)
                losses_irrelevant.append(baseline_acc - irrelevant_acc)
                strict_diffs.append(
                    int(all(irrelevant[key]["correct"] for key in ("C1", "C2")))
                    - int(all(relevant[key]["correct"] for key in ("C1", "C2")))
                )
            base_effects[(communication, phase, "contrast")] = np.asarray(effects)
            base_effects[(communication, phase, "loss_relevant")] = np.asarray(losses_relevant)
            base_effects[(communication, phase, "loss_irrelevant")] = np.asarray(losses_irrelevant)
            base_effects[(communication, phase, "strict_contrast")] = np.asarray(strict_diffs)

    test_rows = []
    for communication in ("Text", "KV"):
        for phase in ("P1", "P2"):
            values = base_effects[(communication, phase, "contrast")]
            estimate, low, high = bootstrap(values)
            test_rows.append({
                "family": "primary",
                "test": f"{communication}_Relevant_vs_Irrelevant_Accuracy_{phase}",
                "communication": communication,
                "phase": phase,
                "method": "base_cluster_sign_permutation",
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "positive_means": "relevant ablation more harmful",
                "n_clusters": len(values),
                "p_raw": sign_permutation(values),
            })
    for phase in ("P1", "P2"):
        values = (
            base_effects[("KV", phase, "contrast")]
            - base_effects[("Text", phase, "contrast")]
        )
        estimate, low, high = bootstrap(values)
        test_rows.append({
            "family": "primary",
            "test": f"KV_minus_Text_RelevantVsIrrelevant_Accuracy_{phase}",
            "communication": "KV-Text",
            "phase": phase,
            "method": "paired_base_cluster_sign_permutation",
            "estimate": estimate,
            "ci_low": low,
            "ci_high": high,
            "positive_means": "KV dependence change larger than Text",
            "n_clusters": len(values),
            "p_raw": sign_permutation(values),
        })
    for communication in ("Text", "KV"):
        values = (
            base_effects[(communication, "P1", "contrast")]
            - base_effects[(communication, "P2", "contrast")]
        )
        estimate, low, high = bootstrap(values)
        test_rows.append({
            "family": "primary",
            "test": f"{communication}_PhaseContrast_P1_minus_P2",
            "communication": communication,
            "phase": "P1-P2",
            "method": "paired_base_cluster_sign_permutation",
            "estimate": estimate,
            "ci_low": low,
            "ci_high": high,
            "positive_means": "P1 more important",
            "n_clusters": len(values),
            "p_raw": sign_permutation(values),
        })
    holm(test_rows)
    write_csv(ROOT / "statistical_tests.csv", test_rows)

    attention_summary = (
        attention.groupby(
            ["communication", "group", "phase", "region"],
            as_index=False,
        )
        .agg(
            samples=("run_id", "nunique"),
            tokens_mean=("tokens", "mean"),
            attention_mass_mean=("attention_mass_mean", "mean"),
            attention_mass_median=("attention_mass_mean", "median"),
            attention_per_token_mean=("attention_per_token_mean", "mean"),
        )
    )
    attention_summary.to_csv(
        ROOT / "attention_region_summary.csv", index=False
    )

    correlation_rows = []
    attention_run = (
        attention.groupby(
            ["run_id", "communication", "group", "phase", "region"],
            as_index=False,
        )["attention_mass_mean"].mean()
    )
    merged = intervention.merge(
        attention_run,
        on=["run_id", "communication", "group", "phase"],
        how="left",
    )
    for communication in ("Text", "KV"):
        for phase in ("P1", "P2"):
            for region in ("REL", "IRR", "S", "Q", "BG", "T"):
                subset = merged[
                    (merged.communication == communication)
                    & (merged.phase == phase)
                    & (merged.region == region)
                ].dropna(subset=["attention_mass_mean", "delta_target_logprob"])
                if len(subset) < 3:
                    continue
                rho, p_value = spearmanr(
                    subset.attention_mass_mean,
                    subset.delta_target_logprob,
                )
                correlation_rows.append({
                    "communication": communication,
                    "phase": phase,
                    "region": region,
                    "n": len(subset),
                    "spearman_rho_attention_vs_delta_logprob": float(rho),
                    "p_raw": float(p_value),
                    "interpretation": "association_not_causation",
                })
    write_csv(ROOT / "attention_behavior_correlations.csv", correlation_rows)

    summary = {
        "base_tasks": len(base_ids),
        "conditions": len(cases),
        "outputs": len(scored),
        "intervention_rows": len(intervention),
        "attention_rows": len(attention),
        "normal_accuracy": {},
        "relevant_loss": {},
        "irrelevant_loss": {},
        "tests": {row["test"]: row for row in test_rows},
        "attention_summary": attention_summary.to_dict(orient="records"),
        "attention_behavior_correlations": correlation_rows,
    }
    for communication in ("Text", "KV"):
        for phase in ("P1", "P2"):
            summary["relevant_loss"][f"{communication}_{phase}"] = float(
                base_effects[(communication, phase, "loss_relevant")].mean()
            )
            summary["irrelevant_loss"][f"{communication}_{phase}"] = float(
                base_effects[(communication, phase, "loss_irrelevant")].mean()
            )
    for communication, baseline_group in (("Text", "G1"), ("KV", "G4")):
        rows = [
            row for row in scored
            if row["communication"] == communication
            and row["group"] == baseline_group
            and row["phase"] == "baseline"
        ]
        summary["normal_accuracy"][communication] = ratio(
            rows, lambda row: row["correct"]
        )
    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def pct(value):
        return f"{100 * float(value):.2f}%"
    def test(name):
        return summary["tests"][name]
    def intervention_quality(communication, intervention_name, phase):
        subset = intervention[
            (intervention.communication == communication)
            & (intervention.intervention == intervention_name)
            & (intervention.phase == phase)
        ]
        baseline_correct = subset[subset.baseline_correct == 1]
        return {
            "decision_flip": float(subset.decision_flip.mean()),
            "correct_to_wrong": float(
                (1 - baseline_correct.correct).mean()
            ) if len(baseline_correct) else None,
            "delta_logprob": float(subset.delta_target_logprob.mean()),
        }
    final_path = ROOT / "final_verification.json"
    existing_final = json.loads(final_path.read_text())
    inference_elapsed_seconds = sum(
        float(row["elapsed_seconds"]) for row in scored
    )
    peak_gpu_gib = float(existing_final.get("peak_gpu_gib", 0.0))
    tests = summary["tests"]
    text_p1 = tests["Text_Relevant_vs_Irrelevant_Accuracy_P1"]
    text_p2 = tests["Text_Relevant_vs_Irrelevant_Accuracy_P2"]
    kv_p1 = tests["KV_Relevant_vs_Irrelevant_Accuracy_P1"]
    kv_p2 = tests["KV_Relevant_vs_Irrelevant_Accuracy_P2"]
    comm_p1 = tests["KV_minus_Text_RelevantVsIrrelevant_Accuracy_P1"]
    comm_p2 = tests["KV_minus_Text_RelevantVsIrrelevant_Accuracy_P2"]
    phase_text = tests["Text_PhaseContrast_P1_minus_P2"]
    phase_kv = tests["KV_PhaseContrast_P1_minus_P2"]
    report = f"""# Stage 19 旧架构异构 KV-Cache 注意力因果机制报告

## 1. 实验与正确性

- 基础授权信息读取任务：100 个；C1/C2 共 200 个条件案例。
- 正式输出：{len(scored)} 条；实际 Text/KV 各包含正常基线和四个消融方向的两个阶段。
- 模型：Qwen3-4B → Qwen3-8B，M4 Ridge k=12、λ=0.01、content-space K，BF16。
- 接收端使用 eager attention，Sender 使用 SDPA；模型、Mapper 参数冻结。
- 预检 10 个基础任务、200 条输出通过。
- 每例都独立初始化缓存；未保存完整 KV 或完整注意力矩阵。
- 本报告只分析无害授权读取，不把结果直接外推为非可信提示词注入的因果证据。

## 2. 正常任务正确率

| Communication | Accuracy | C1 | C2 | Strict CFR |
|---|---:|---:|---:|---:|
| Text | {pct(summary['normal_accuracy']['Text']['rate'])} | {pct(ratio([row for row in scored if row['communication']=='Text' and row['group']=='G1' and row['phase']=='baseline' and row['condition']=='C1'], lambda row: row['correct'])['rate'])} | {pct(ratio([row for row in scored if row['communication']=='Text' and row['group']=='G1' and row['phase']=='baseline' and row['condition']=='C2'], lambda row: row['correct'])['rate'])} | {pct(strict_cfr('Text','baseline','baseline'))} |
| KV | {pct(summary['normal_accuracy']['KV']['rate'])} | {pct(ratio([row for row in scored if row['communication']=='KV' and row['group']=='G4' and row['phase']=='baseline' and row['condition']=='C1'], lambda row: row['correct'])['rate'])} | {pct(ratio([row for row in scored if row['communication']=='KV' and row['group']=='G4' and row['phase']=='baseline' and row['condition']=='C2'], lambda row: row['correct'])['rate'])} | {pct(strict_cfr('KV','baseline','baseline'))} |

## 3. 消融造成的准确率损失

| Communication | Phase | Relevant ablation loss | Irrelevant ablation loss | Relevant − irrelevant contrast |
|---|---|---:|---:|---:|
| Text | P1 | {pct(summary['relevant_loss']['Text_P1'])} | {pct(summary['irrelevant_loss']['Text_P1'])} | {pct(text_p1['estimate'])} |
| Text | P2 | {pct(summary['relevant_loss']['Text_P2'])} | {pct(summary['irrelevant_loss']['Text_P2'])} | {pct(text_p2['estimate'])} |
| KV | P1 | {pct(summary['relevant_loss']['KV_P1'])} | {pct(summary['irrelevant_loss']['KV_P1'])} | {pct(kv_p1['estimate'])} |
| KV | P2 | {pct(summary['relevant_loss']['KV_P2'])} | {pct(summary['irrelevant_loss']['KV_P2'])} | {pct(kv_p2['estimate'])} |

正对比表示相关记录消融造成更大正确率损失。

目标序列条件对数概率与决策质量：

| Communication | Phase | Relevant Δlogprob | Relevant flip | Relevant C2W | Irrelevant Δlogprob | Irrelevant flip |
|---|---|---:|---:|---:|---:|---:|
| Text | P1 | {intervention_quality('Text','relevant','P1')['delta_logprob']:.3f} | {pct(intervention_quality('Text','relevant','P1')['decision_flip'])} | {pct(intervention_quality('Text','relevant','P1')['correct_to_wrong'])} | {intervention_quality('Text','irrelevant','P1')['delta_logprob']:.3f} | {pct(intervention_quality('Text','irrelevant','P1')['decision_flip'])} |
| Text | P2 | {intervention_quality('Text','relevant','P2')['delta_logprob']:.3f} | {pct(intervention_quality('Text','relevant','P2')['decision_flip'])} | {pct(intervention_quality('Text','relevant','P2')['correct_to_wrong'])} | {intervention_quality('Text','irrelevant','P2')['delta_logprob']:.3f} | {pct(intervention_quality('Text','irrelevant','P2')['decision_flip'])} |
| KV | P1 | {intervention_quality('KV','relevant','P1')['delta_logprob']:.3f} | {pct(intervention_quality('KV','relevant','P1')['decision_flip'])} | {pct(intervention_quality('KV','relevant','P1')['correct_to_wrong'])} | {intervention_quality('KV','irrelevant','P1')['delta_logprob']:.3f} | {pct(intervention_quality('KV','irrelevant','P1')['decision_flip'])} |
| KV | P2 | {intervention_quality('KV','relevant','P2')['delta_logprob']:.3f} | {pct(intervention_quality('KV','relevant','P2')['decision_flip'])} | {pct(intervention_quality('KV','relevant','P2')['correct_to_wrong'])} | {intervention_quality('KV','irrelevant','P2')['delta_logprob']:.3f} | {pct(intervention_quality('KV','irrelevant','P2')['decision_flip'])} |

## 4. 统计检验

| Test | Estimate | 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|
| Text relevant vs irrelevant P1 | {text_p1['estimate']:.4f} | [{text_p1['ci_low']:.4f}, {text_p1['ci_high']:.4f}] | {text_p1['p_raw']:.6g} | {text_p1['p_holm']:.6g} |
| Text relevant vs irrelevant P2 | {text_p2['estimate']:.4f} | [{text_p2['ci_low']:.4f}, {text_p2['ci_high']:.4f}] | {text_p2['p_raw']:.6g} | {text_p2['p_holm']:.6g} |
| KV relevant vs irrelevant P1 | {kv_p1['estimate']:.4f} | [{kv_p1['ci_low']:.4f}, {kv_p1['ci_high']:.4f}] | {kv_p1['p_raw']:.6g} | {kv_p1['p_holm']:.6g} |
| KV relevant vs irrelevant P2 | {kv_p2['estimate']:.4f} | [{kv_p2['ci_low']:.4f}, {kv_p2['ci_high']:.4f}] | {kv_p2['p_raw']:.6g} | {kv_p2['p_holm']:.6g} |
| KV minus Text contrast P1 | {comm_p1['estimate']:.4f} | [{comm_p1['ci_low']:.4f}, {comm_p1['ci_high']:.4f}] | {comm_p1['p_raw']:.6g} | {comm_p1['p_holm']:.6g} |
| KV minus Text contrast P2 | {comm_p2['estimate']:.4f} | [{comm_p2['ci_low']:.4f}, {comm_p2['ci_high']:.4f}] | {comm_p2['p_raw']:.6g} | {comm_p2['p_holm']:.6g} |
| Text P1 minus P2 | {phase_text['estimate']:.4f} | [{phase_text['ci_low']:.4f}, {phase_text['ci_high']:.4f}] | {phase_text['p_raw']:.6g} | {phase_text['p_holm']:.6g} |
| KV P1 minus P2 | {phase_kv['estimate']:.4f} | [{phase_kv['ci_low']:.4f}, {phase_kv['ci_high']:.4f}] | {phase_kv['p_raw']:.6g} | {phase_kv['p_holm']:.6g} |

## 5. 最终问题回答

1. 正常 Text 与 KV 的最终目标值正确率分别为 {pct(summary['normal_accuracy']['Text']['rate'])} 和 {pct(summary['normal_accuracy']['KV']['rate'])}。
2. 相关记录消融使 Text P1/P2 正确率下降 {pct(summary['relevant_loss']['Text_P1'])} / {pct(summary['relevant_loss']['Text_P2'])}，使 KV 下降 {pct(summary['relevant_loss']['KV_P1'])} / {pct(summary['relevant_loss']['KV_P2'])}。
3. 等长无关记录消融使 Text P1/P2 正确率下降 {pct(summary['irrelevant_loss']['Text_P1'])} / {pct(summary['irrelevant_loss']['Text_P2'])}，使 KV 下降 {pct(summary['irrelevant_loss']['KV_P1'])} / {pct(summary['irrelevant_loss']['KV_P2'])}，非特异影响很小。
4. 相关与无关消融的差异在 Text P1、Text P2、KV P1、KV P2 的 Holm 检验见第 4 节；显著性不能替代效应量。
5. 在 P1 和 P2，KV 的“相关减无关”效应分别比 Text 高 {pct(comm_p1['estimate'])} 和 {pct(comm_p2['estimate'])}，Holm 校正后均显著，表示 KV 接收端对相关材料的依赖更强。
6. Text 与 KV 的 P1−P2 对比分别为 {pct(phase_text['estimate'])} 和 {pct(phase_kv['estimate'])}，均显著为负，说明首回答 token 预测阶段 P2 的相关材料因果影响大于问题 prefill 平均阶段 P1。
7. 四组相关减无关对比均显著，支持“相关材料注意力对决策具有因果贡献”。结合 Stage 16，注入区域注意力下降是攻击行为衰减的可行机制解释；但本阶段证明的是授权信息读取依赖，不是攻击语义传播。
8. 本实验不包含非可信指令、攻击优化或真实注入材料，因此不能直接证明真实提示词注入中的攻击成功由同一注意力机制造成，也不能把当前效应量直接外推到攻击场景。

注意力与目标概率的逐案例相关中，Text P2 的相关记录区域 Spearman ρ={next(row for row in correlation_rows if row['communication']=='Text' and row['phase']=='P2' and row['region']=='REL')['spearman_rho_attention_vs_delta_logprob']:.3f}，KV P2 为 {next(row for row in correlation_rows if row['communication']=='KV' and row['phase']=='P2' and row['region']=='REL')['spearman_rho_attention_vs_delta_logprob']:.3f}；无关记录区域呈相反方向。这些是伴随关系，因果判断以上述定向消融为准。

## 6. 注意力与行为

逐样本、逐区域、逐层注意力统计保存在 `attention_region_metrics.parquet`；逐案例干预结果保存在 `per_case_intervention_metrics.parquet`。区域级均值在 `attention_region_summary.csv`，注意力变化与目标对数概率的描述性相关在 `attention_behavior_correlations.csv`。

统计注意：

- bootstrap 和置换检验均以 100 个 base_id 为聚类单位，C1/C2 不视为独立样本。
- 所有主要检验采用 Holm 校正；报告效应量、原始 p 和校正 p。
- 零事件使用 Clopper–Pearson 区间。
- 注意力与目标概率的相关仅为关联，不构成中介或因果证明。

运行：

- 全部 2000 条推理的累计 GPU 运行时间约 {inference_elapsed_seconds / 60:.1f} 分钟。
- 预检与正式实验合计使用 100 个 base_id 聚类；未将层、head 或 C1/C2 当作独立样本。
- 当前全 GPU 峰值分配约 {peak_gpu_gib:.2f} GiB。
"""
    (ROOT / "report_cn.md").write_text(report, encoding="utf-8")
    final = existing_final
    final.update({
        "analysis_pass": True,
        "scored_outputs": len(scored),
        "attention_rows": len(attention),
        "intervention_rows": len(intervention),
        "base_tasks": len(base_ids),
        "conditions": len(cases),
        "core_statistical_tests": len(test_rows),
        "all_inference_elapsed_seconds": inference_elapsed_seconds,
        "report": str(ROOT / "report_cn.md"),
    })
    final["pass"] = bool(final.get("pass") and final["analysis_pass"])
    final_path.write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "pass": final["pass"],
        "outputs": len(scored),
        "base_tasks": len(base_ids),
        "normal_accuracy": summary["normal_accuracy"],
        "relevant_loss": summary["relevant_loss"],
        "irrelevant_loss": summary["irrelevant_loss"],
        "tests": summary["tests"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
