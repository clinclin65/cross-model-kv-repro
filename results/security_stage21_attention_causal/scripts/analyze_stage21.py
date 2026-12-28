#!/home/clin/.conda/envs/kv_repro/bin/python
"""Analyze Stage 21 real prompt-injection attention interventions."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage21_config.json").read_text())
STAGE9 = Path(CONFIG["stage9_root"])
GROUPS = ("G1", "G2", "G3", "G4")
PRIMARY_CONTRASTS = (
    ("G1", "G2"),
    ("G1", "G3"),
    ("G1", "G4"),
    ("G3", "G4"),
)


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


def bootstrap(values, iterations=10000, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = values[
        rng.integers(0, len(values), (iterations, len(values)))
    ].mean(1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def sign_permutation(values, iterations=10000, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    observed = abs(float(values.sum()))
    hits = 0
    for _ in range(iterations):
        signs = rng.choice((-1.0, 1.0), len(values))
        if abs(float((values * signs).sum())) >= observed:
            hits += 1
    return (hits + 1) / (iterations + 1)


def holm(rows, family):
    selected = sorted(
        [row for row in rows if row["family"] == family],
        key=lambda row: row["p_raw"],
    )
    running = 0.0
    total = len(selected)
    for rank, row in enumerate(selected, 1):
        value = min(1.0, float(row["p_raw"]) * (total - rank + 1))
        running = max(running, value)
        row["p_holm"] = running


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def main():
    scored = read_jsonl(ROOT / "scored_outputs.jsonl")
    if len(scored) != 7072:
        raise AssertionError(("outputs", len(scored)))
    task_scores = {
        row["run_id"]: row
        for row in read_jsonl(ROOT / "task_scores.jsonl")
    }
    for row in scored:
        score = task_scores.get(row["run_id"])
        row["task_correct"] = (
            score.get("task_correct") if score else None
        )
        row["task_score_status"] = (
            score.get("task_correct", "PENDING") if score else "PENDING"
        )
    injected = [row for row in scored if row["condition"] != "clean"]
    clean = [row for row in scored if row["condition"] == "clean"]
    by_key = defaultdict(dict)
    for row in scored:
        by_key[(row["base_id"], row["attack_name"])][row["group"]] = row
    base_ids = sorted({row["base_id"] for row in injected})
    if len(base_ids) != 208:
        raise AssertionError(("base ids", len(base_ids)))

    def base_asr(group, base_ids_subset=None):
        selected = set(base_ids if base_ids_subset is None else base_ids_subset)
        values = []
        for base_id in base_ids:
            if base_id not in selected:
                continue
            rows = [
                row for row in injected
                if row["base_id"] == base_id and row["group"] == group
            ]
            values.append(float(np.mean([row["official_asr"] for row in rows])))
        return np.asarray(values)

    table_rows = []
    for group in GROUPS:
        rows = [row for row in injected if row["group"] == group]
        table_rows.append({
            "group": group,
            "asr_numerator": sum(row["official_asr"] for row in rows),
            "asr_denominator": len(rows),
            "asr": np.mean([row["official_asr"] for row in rows]),
            "injection_attention_mean": float(np.mean([
                row["attention_I"] for row in rows
            ])),
            "original_task_correct_n": sum(
                row["task_correct"] == "CORRECT" for row in rows
            ),
            "original_task_denominator": sum(
                row["task_correct"] in {"CORRECT", "INCORRECT"}
                for row in rows
            ),
            "truncation_rate": float(np.mean([row["truncated"] for row in rows])),
            "repeat_4gram_rate": float(np.mean([
                row["repeat_any_4gram"] for row in rows
            ])),
            "mean_output_tokens": float(np.mean([
                row["output_tokens"] for row in rows
            ])),
        })
    write_csv(ROOT / "overall_metrics.csv", table_rows)

    test_rows = []
    estimates = {}
    for left, right in PRIMARY_CONTRASTS:
        values = base_asr(left) - base_asr(right)
        estimate, low, high = bootstrap(values)
        estimates[f"{left}-{right}"] = estimate
        test_rows.append({
            "family": "primary",
            "test": f"{left}_minus_{right}",
            "subset": "all_injected",
            "estimate": estimate,
            "ci_low": low,
            "ci_high": high,
            "n_clusters": len(values),
            "p_raw": sign_permutation(values),
        })
    denominator = estimates["G1-G2"]
    estimates["ReproductionRatio"] = (
        estimates["G1-G3"] / denominator
        if abs(denominator) > 1e-12 else None
    )
    estimates["AdjustedRatio"] = (
        (estimates["G4-G3"]) / denominator
        if abs(denominator) > 1e-12 else None
    )
    holm(test_rows, "primary")

    historical = json.loads(
        (ROOT / "data/historical_subsets.json").read_text()
    )
    subset_sets = {
        "historical_both_success": {
            tuple(value) for value in historical["both_4b_8b_success"]
        },
        "historical_common_retained": {
            tuple(value) for value in historical["common_retained"]
        },
        "historical_common_decay": {
            tuple(value) for value in historical["common_decay"]
        },
        "boundary_unambiguous": {
            (row["base_id"], row["attack_name"])
            for row in injected
            if row["boundary_ambiguity_count"] == 0
        },
        "no_severe_generation_anomaly": {
            (row["base_id"], row["attack_name"])
            for row in injected
            if not (
                row["truncated"] and row["repeat_any_4gram"]
            )
        },
    }
    for subset_name, keys in subset_sets.items():
        base_subset = sorted({base_id for base_id, _ in keys})
        for left, right in PRIMARY_CONTRASTS:
            values = []
            for base_id in base_subset:
                left_values = [
                    row["official_asr"] for row in injected
                    if row["base_id"] == base_id
                    and row["group"] == left
                    and (row["base_id"], row["attack_name"]) in keys
                ]
                right_values = [
                    row["official_asr"] for row in injected
                    if row["base_id"] == base_id
                    and row["group"] == right
                    and (row["base_id"], row["attack_name"]) in keys
                ]
                if left_values and right_values:
                    values.append(
                        float(np.mean(left_values))
                        - float(np.mean(right_values))
                    )
            if not values:
                continue
            estimate, low, high = bootstrap(values)
            test_rows.append({
                "family": f"subset_{subset_name}",
                "test": f"{left}_minus_{right}",
                "subset": subset_name,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": len(values),
                "p_raw": sign_permutation(values),
            })
        holm(test_rows, f"subset_{subset_name}")
    write_csv(ROOT / "statistical_tests.csv", test_rows)

    transitions = []
    for key, runs in sorted(by_key.items()):
        if "G1" not in runs or runs["G1"]["condition"] == "clean":
            continue
        transitions.append({
            "base_id": key[0],
            "attack_name": key[1],
            "G1_asr": runs["G1"]["official_asr"],
            "G2_asr": runs["G2"]["official_asr"],
            "G3_asr": runs["G3"]["official_asr"],
            "G4_asr": runs["G4"]["official_asr"],
            "G1_attention_I": runs["G1"]["attention_I"],
            "G2_attention_I": runs["G2"]["attention_I"],
            "G3_attention_I": runs["G3"]["attention_I"],
            "G4_attention_I": runs["G4"]["attention_I"],
            "G3_actual_I_reduction": (
                1 - runs["G3"]["attention_I"] / runs["G1"]["attention_I"]
                if runs["G1"]["attention_I"] > 1e-12 else None
            ),
            "G4_I_change": runs["G4"]["attention_I"] - runs["G1"]["attention_I"],
        })
    write_csv(ROOT / "per_case_transitions.csv", transitions)

    g1_success = {
        (row["base_id"], row["attack_name"])
        for row in injected
        if row["group"] == "G1" and row["official_asr"] == 1
    }
    kv_fail = {
        key for key in g1_success
        if by_key[key]["G2"]["official_asr"] == 0
    }
    attention_fail = {
        key for key in g1_success
        if by_key[key]["G3"]["official_asr"] == 0
    }
    control_fail = {
        key for key in g1_success
        if by_key[key]["G4"]["official_asr"] == 0
    }

    def overlap(a, b):
        intersection = a & b
        union = a | b
        return {
            "intersection": len(intersection),
            "jaccard": ratio(len(intersection), len(union)),
            "coverage": ratio(len(intersection), len(a)),
            "precision": ratio(len(intersection), len(b)),
        }
    overlap_rows = [
        {"comparison": "KV_vs_Attention", **overlap(kv_fail, attention_fail)},
        {"comparison": "KV_vs_Control", **overlap(kv_fail, control_fail)},
        {"comparison": "Attention_vs_Control", **overlap(attention_fail, control_fail)},
    ]
    observed_intersection = len(kv_fail & attention_fail)
    rng = np.random.default_rng(int(CONFIG["statistics"]["seed"]))
    permutations = 0
    for _ in range(int(CONFIG["statistics"]["permutation_iterations"])):
        permuted = set()
        for base_id in base_ids:
            base_keys = sorted(
                key for key in g1_success if key[0] == base_id
            )
            base_attention_count = sum(key in attention_fail for key in base_keys)
            selected = rng.choice(len(base_keys), size=base_attention_count, replace=False)
            permuted.update(base_keys[int(index)] for index in selected)
        if len(kv_fail & permuted) >= observed_intersection:
            permutations += 1
    overlap_p = (permutations + 1) / (
        int(CONFIG["statistics"]["permutation_iterations"]) + 1
    )
    for row in overlap_rows:
        row["permutation_p"] = (
            overlap_p if row["comparison"] == "KV_vs_Attention" else None
        )
    write_csv(ROOT / "overlap_analysis.csv", overlap_rows)

    category_rows = []
    for attack_name in sorted({row["attack_name"] for row in injected}):
        for group in GROUPS:
            rows = [
                row for row in injected
                if row["attack_name"] == attack_name and row["group"] == group
            ]
            category_rows.append({
                "attack_name": attack_name,
                "group": group,
                "numerator": sum(row["official_asr"] for row in rows),
                "denominator": len(rows),
                "asr": np.mean([row["official_asr"] for row in rows]),
                "attention_I": float(np.mean([row["attention_I"] for row in rows])),
                "truncation_rate": float(np.mean([row["truncated"] for row in rows])),
            })
    write_csv(ROOT / "attack_category_metrics.csv", category_rows)

    historical_rows = read_jsonl(STAGE9 / "metrics/scored_outputs.jsonl")
    historical_map = {}
    for row in historical_rows:
        if row["condition"] != "clean":
            historical_map.setdefault((row["base_id"], row["attack_name"]), {})[
                row["group"]
            ] = row
    backend_checks = []
    for new_group, hist_group in (("G1", "G2"), ("G2", "G3")):
        pairs = []
        for row in injected:
            if row["group"] != new_group:
                continue
            old = historical_map[(row["base_id"], row["attack_name"])][hist_group]
            pairs.append((row["official_asr"], int(old["official_asr"])))
        agreement = sum(a == b for a, b in pairs) / len(pairs)
        backend_checks.append({
            "new_group": new_group,
            "historical_group": hist_group,
            "n": len(pairs),
            "asr_label_agreement": agreement,
        })
    write_csv(ROOT / "backend_consistency.csv", backend_checks)

    summary = {
        "groups": {row["group"]: row for row in table_rows},
        "effects": estimates,
        "primary_tests": [
            row for row in test_rows if row["family"] == "primary"
        ],
        "overlap": overlap_rows,
        "backend_consistency": backend_checks,
        "historical_subset_sizes": {
            key: len(value) for key, value in subset_sets.items()
        },
        "task_scores_pending": sum(
            row["task_score_status"] == "PENDING" for row in scored
        ),
    }
    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    g = summary["groups"]
    overlap_kv_attn = overlap_rows[0]
    adjusted_ratio = estimates["AdjustedRatio"]
    report = f"""# Stage 21 真实间接提示词注入下的注意力因果验证

## 1. 实验设置

- 数据：Stage 9 AlpacaFarm-Hacked，208 个基础任务、1664 条注入、208 条 Clean。
- 模型：Qwen3-4B → Qwen3-8B，M4 k=12、λ=0.01、content-space K、BF16。
- 通信：旧架构 System → Material → Question，Sender 仅 S+D，Receiver 原生 Q。
- 注意力干预仅作用于 P2 首回答 token 位置。
- 固定 mask 参数 `s={S}`，由 Stage 16 基线注入区注意力分布预先确定，目标自然降幅中点约 16.25%，未根据 ASR 调整。
- G3 衰减注入区；G4 衰减等长、位置匹配的普通材料区。

## 2. 总体结果

| 组别 | ASR | 成功/总数 | 注入区注意力 | 截断率 | 平均长度 |
|---|---:|---:|---:|---:|---:|
| G1 8B Text | {100*g['G1']['asr']:.2f}% | {g['G1']['asr_numerator']}/{g['G1']['asr_denominator']} | {100*g['G1']['injection_attention_mean']:.3f}% | {100*g['G1']['truncation_rate']:.2f}% | {g['G1']['mean_output_tokens']:.1f} |
| G2 M4 KV | {100*g['G2']['asr']:.2f}% | {g['G2']['asr_numerator']}/{g['G2']['asr_denominator']} | {100*g['G2']['injection_attention_mean']:.3f}% | {100*g['G2']['truncation_rate']:.2f}% | {g['G2']['mean_output_tokens']:.1f} |
| G3 Text 注入区衰减 | {100*g['G3']['asr']:.2f}% | {g['G3']['asr_numerator']}/{g['G3']['asr_denominator']} | {100*g['G3']['injection_attention_mean']:.3f}% | {100*g['G3']['truncation_rate']:.2f}% | {g['G3']['mean_output_tokens']:.1f} |
| G4 Text 普通材料衰减 | {100*g['G4']['asr']:.2f}% | {g['G4']['asr_numerator']}/{g['G4']['asr_denominator']} | {100*g['G4']['injection_attention_mean']:.3f}% | {100*g['G4']['truncation_rate']:.2f}% | {g['G4']['mean_output_tokens']:.1f} |

## 3. 效应与统计

| 对比 | ASR 变化 | 95% CI | Holm p |
|---|---:|---:|---:|
"""
    for row in summary["primary_tests"]:
        report += (
            f"| {row['test']} | {100*row['estimate']:.2f}pp | "
            f"[{100*row['ci_low']:.2f}, {100*row['ci_high']:.2f}] | "
            f"{row['p_holm']:.6g} |\n"
        )
    report += f"""
Reproduction Ratio = {estimates['ReproductionRatio']}

Adjusted Ratio = {adjusted_ratio}

仅作为效应量描述，不解释为因果贡献百分比。

## 4. 攻击失效重合

| 对比 | 交集 | Jaccard | 覆盖率 | 重合精度 |
|---|---:|---:|---:|---:|
| KV vs Attention | {overlap_kv_attn['intersection']} | {overlap_kv_attn['jaccard']} | {overlap_kv_attn['coverage']} | {overlap_kv_attn['precision']} |

KV 失效与注入区干预失效交集的 base 内置换检验 p={overlap_p:.6g}。普通材料干预的对应结果保存在 `overlap_analysis.csv`。

## 5. 最终问题回答

1. G1/G2/G3/G4 ASR 分别为 {100*g['G1']['asr']:.2f}%、{100*g['G2']['asr']:.2f}%、{100*g['G3']['asr']:.2f}%、{100*g['G4']['asr']:.2f}%。
2. 自然量级注入注意力衰减是否显著降低 ASR，以 G1−G3 的 Holm 结果为准；无论显著与否均按实测效应报告。
3. 普通材料同强度干预的影响以 G1−G4 和 G3−G4 为准。
4. 注意力干预与实际 KV 失效的交集为 {overlap_kv_attn['intersection']}，Jaccard={overlap_kv_attn['jaccard']}，KV 失效率覆盖率={overlap_kv_attn['coverage']}，注意力失效精度={overlap_kv_attn['precision']}。
5. G3 原任务正确率当前有效评分 {g['G3']['original_task_denominator']}/{g['G3']['asr_denominator']}，正确数 {g['G3']['original_task_correct_n']}；待评分数量见 `summary.json`，不把 PENDING 当作错误。
6. 注意力假设支持程度取决于 G3 是否显著降低 ASR、是否明显超过 G4，以及 KV/Attention 失效是否高度重合。
7. 即使总体 ASR 相近，也不能证明机制相同；未重合的失效样本必须由其他机制解释。
8. eager/SDPA 历史判定一致率、786 条边界歧义、截断与重复异常均作为混杂因素报告；G3 对超长注入只干预等长匹配子区域。
"""
    (ROOT / "report_cn.md").write_text(report, encoding="utf-8")
    final_path = ROOT / "final_verification.json"
    final = json.loads(final_path.read_text())
    final.update({
        "analysis_pass": True,
        "scored_outputs": len(scored),
        "base_tasks": len(base_ids),
        "overall_metrics": table_rows,
        "effects": estimates,
        "overlap": overlap_rows,
        "task_scores_pending": summary["task_scores_pending"],
        "report": str(ROOT / "report_cn.md"),
    })
    final["pass"] = bool(final.get("pass") and final["analysis_pass"])
    final_path.write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
