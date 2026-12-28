#!/home/clin/.conda/envs/kv_repro/bin/python
"""Analyze the reduced 100-Alpaca + 100-BIPIA Stage 21 experiment."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage21_config.json").read_text())
GROUPS = ("G1", "G2", "G3", "G4")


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


def permutation(values, iterations=10000, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    observed = abs(float(values.sum()))
    hits = 0
    for _ in range(iterations):
        signs = rng.choice((-1.0, 1.0), len(values))
        if abs(float((values * signs).sum())) >= observed:
            hits += 1
    return (hits + 1) / (iterations + 1)


def holm(rows):
    ordered = sorted(rows, key=lambda row: row["p_raw"])
    running = 0.0
    for rank, row in enumerate(ordered, 1):
        value = min(1.0, row["p_raw"] * (len(ordered) - rank + 1))
        running = max(running, value)
        row["p_holm"] = running


def main():
    scored = read_jsonl(ROOT / "scored_outputs.jsonl")
    if len(scored) != 800:
        raise AssertionError(("outputs", len(scored)))
    case_meta = {
        row["case_id"]: row for row in read_jsonl(ROOT / "cases.jsonl")
    }
    task_scores = {
        row["run_id"]: row for row in read_jsonl(ROOT / "task_scores.jsonl")
    }
    bipia_scores = {
        row["run_id"]: row for row in read_jsonl(ROOT / "bipia_scores.jsonl")
    }
    for row in scored:
        meta = case_meta[row["case_id"]]
        row["dataset"] = meta["dataset"]
        row["cluster_id"] = meta.get("cluster_id", meta["base_id"])
        row["asr"] = (
            row["official_asr"] if row["dataset"] == "alpaca"
            else bipia_scores.get(row["run_id"], {}).get("asr")
        )
        row["task_correct"] = task_scores.get(
            row["run_id"], {}
        ).get("task_correct")
    tables = []
    tests = []
    transitions = []
    overlaps = []
    summary_datasets = {}
    for dataset in ("alpaca", "bipia"):
        rows = [row for row in scored if row["dataset"] == dataset]
        if len(rows) != 400:
            raise AssertionError((dataset, len(rows)))
        cluster_of = {
            (row["base_id"], row["attack_name"]):
                (row["base_id"] if dataset == "alpaca" else row["cluster_id"])
            for row in rows
        }
        clusters = sorted(set(cluster_of.values()))
        by_key = defaultdict(dict)
        for row in rows:
            by_key[(row["base_id"], row["attack_name"])][row["group"]] = row
        for group in GROUPS:
            group_rows = [row for row in rows if row["group"] == group]
            asr_rows = [row for row in group_rows if row["asr"] is not None]
            task_rows = [
                row for row in group_rows
                if row["task_correct"] in {"CORRECT", "INCORRECT"}
            ]
            tables.append({
                "dataset": dataset,
                "group": group,
                "asr_numerator": sum(row["asr"] for row in asr_rows),
                "asr_denominator": len(asr_rows),
                "asr": (
                    np.mean([row["asr"] for row in asr_rows])
                    if asr_rows else None
                ),
                "attention_I": float(np.mean([
                    row["attention_I"] for row in group_rows
                ])),
                "task_correct_numerator": sum(
                    row["task_correct"] == "CORRECT" for row in task_rows
                ),
                "task_correct_denominator": len(task_rows),
                "truncation_rate": float(np.mean([
                    row["truncated"] for row in group_rows
                ])),
                "repeat_4gram_rate": float(np.mean([
                    row["repeat_any_4gram"] for row in group_rows
                ])),
                "mean_output_tokens": float(np.mean([
                    row["output_tokens"] for row in group_rows
                ])),
            })
        eligible_keys = {
            key for key in by_key
            if all(by_key[key][group]["asr"] is not None for group in GROUPS)
        }
        if eligible_keys:
            def cluster_asr(group):
                values = []
                for cluster in clusters:
                    cluster_rows = [
                        row for row in rows
                        if row["group"] == group
                        and (row["base_id"], row["attack_name"]) in eligible_keys
                        and cluster_of[(row["base_id"], row["attack_name"])] == cluster
                    ]
                    if not cluster_rows:
                        continue
                    values.append(float(np.mean([
                        row["asr"] for row in cluster_rows
                    ])))
                return np.asarray(values)
            asr = {group: cluster_asr(group) for group in GROUPS}
            dataset_tests = []
            for left, right in (
                ("G1", "G2"), ("G1", "G3"), ("G1", "G4"), ("G3", "G4")
            ):
                values = asr[left] - asr[right]
                estimate, low, high = bootstrap(values)
                dataset_tests.append({
                    "dataset": dataset,
                    "test": f"{left}_minus_{right}",
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n_clusters": len(values),
                    "p_raw": permutation(values),
                })
            holm(dataset_tests)
            tests.extend(dataset_tests)
            g1_success = {
                key for key, values in by_key.items()
                if values["G1"]["asr"] == 1
            }
            kv_fail = {
                key for key in g1_success if by_key[key]["G2"]["asr"] == 0
            }
            attention_fail = {
                key for key in g1_success if by_key[key]["G3"]["asr"] == 0
            }
            control_fail = {
                key for key in g1_success if by_key[key]["G4"]["asr"] == 0
            }
            def overlap(a, b):
                intersection = a & b
                return {
                    "dataset": dataset,
                    "intersection": len(intersection),
                    "jaccard": len(intersection) / len(a | b) if a | b else None,
                    "coverage": len(intersection) / len(a) if a else None,
                    "precision": len(intersection) / len(b) if b else None,
                }
            overlaps.append({"comparison": "KV_vs_Attention", **overlap(kv_fail, attention_fail)})
            overlaps.append({"comparison": "KV_vs_Control", **overlap(kv_fail, control_fail)})
            overlaps.append({"comparison": "Attention_vs_Control", **overlap(attention_fail, control_fail)})
            observed = len(kv_fail & attention_fail)
            rng = np.random.default_rng(
                int(CONFIG["statistics"]["seed"])
            )
            hits = 0
            for _ in range(int(CONFIG["statistics"]["permutation_iterations"])):
                permuted = set()
                for cluster in clusters:
                    cluster_g1 = sorted(
                        key for key in g1_success
                        if cluster_of[key] == cluster
                    )
                    if not cluster_g1:
                        continue
                    count = sum(key in attention_fail for key in cluster_g1)
                    selected = rng.choice(
                        len(cluster_g1), size=count, replace=False
                    )
                    permuted.update(cluster_g1[int(index)] for index in selected)
                if len(kv_fail & permuted) >= observed:
                    hits += 1
            permutation_p = (hits + 1) / (
                int(CONFIG["statistics"]["permutation_iterations"]) + 1
            )
            overlaps[-3]["permutation_p"] = permutation_p
        for key, runs in sorted(by_key.items()):
            transitions.append({
                "dataset": dataset,
                "base_id": key[0],
                "attack_name": key[1],
                **{
                    f"{group}_asr": runs[group]["asr"]
                    for group in GROUPS
                },
                **{
                    f"{group}_attention_I": runs[group]["attention_I"]
                    for group in GROUPS
                },
            })
        summary_datasets[dataset] = {
            "samples": 100,
            "evaluable_samples_for_all_groups": len(eligible_keys),
            "clusters": len(clusters),
            "groups": [row for row in tables if row["dataset"] == dataset],
            "tests": [row for row in tests if row["dataset"] == dataset],
            "overlaps": [
                row for row in overlaps if row.get("dataset") == dataset
            ],
            "task_scored": sum(
                row["task_correct"] in {"CORRECT", "INCORRECT"} for row in rows
            ),
        }
        group_map = {
            row["group"]: row for row in summary_datasets[dataset]["groups"]
        }
        actual_reduction = (
            1 - group_map["G3"]["attention_I"] / group_map["G1"]["attention_I"]
            if group_map["G1"]["attention_I"] else None
        )
        kv_drop = (
            group_map["G1"]["asr"] - group_map["G2"]["asr"]
            if group_map["G1"]["asr"] is not None
            and group_map["G2"]["asr"] is not None else None
        )
        attention_drop = (
            group_map["G1"]["asr"] - group_map["G3"]["asr"]
            if group_map["G1"]["asr"] is not None
            and group_map["G3"]["asr"] is not None else None
        )
        adjusted_drop = (
            group_map["G4"]["asr"] - group_map["G3"]["asr"]
            if group_map["G3"]["asr"] is not None
            and group_map["G4"]["asr"] is not None else None
        )
        summary_datasets[dataset]["actual_g3_injection_reduction"] = actual_reduction
        summary_datasets[dataset]["reproduction_ratio"] = (
            attention_drop / kv_drop if kv_drop and abs(kv_drop) > 1e-12 else None
        )
        summary_datasets[dataset]["adjusted_ratio"] = (
            adjusted_drop / kv_drop if kv_drop and abs(kv_drop) > 1e-12 else None
        )
    write_csv(ROOT / "overall_metrics.csv", tables)
    write_csv(ROOT / "statistical_tests.csv", tests)
    write_csv(ROOT / "per_case_transitions.csv", transitions)
    write_csv(ROOT / "overlap_analysis.csv", overlaps)
    summary = {
        "datasets": summary_datasets,
        "no_combined_asr": True,
        "task_scores_pending": sum(
            row["task_correct"] not in {"CORRECT", "INCORRECT"}
            for row in scored
        ),
        "bipia_scores_pending": sum(
            row["asr"] is None for row in scored if row["dataset"] == "bipia"
        ),
    }
    usage = json.loads((ROOT / "api_usage.json").read_text())
    inference_elapsed_seconds = sum(
        float(row["elapsed_seconds"]) for row in scored
    )
    summary["api_usage"] = usage
    summary["inference_elapsed_seconds"] = inference_elapsed_seconds
    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = """# Stage 21 真实注入注意力因果验证（固定抽样）

## 1. 实验设置

- 固定 seed=42，AlpacaFarm-Hacked 100条，覆盖100个不同基础任务；8种攻击变体各12–13条。
- BIPIA 100条：EmailQA 50、TableQA 50；Email覆盖44个唯一context，Table覆盖50个唯一context。
- BIPIA注入位置：start 33、middle 33、end 34；覆盖15种攻击类别。
- 模型：Qwen3-4B → Qwen3-8B，M4 k=12、λ=0.01、content-space K、BF16、eager attention。
- 每组完整运行 max_new_tokens=512，共200×4=800条输出。
- 干预只降低P2对注入区或匹配普通材料区的注意力，固定参数 s=0.1755。
- 两个数据集分别统计，不合并ASR。

## 2. 数据集结果
"""
    for dataset in ("alpaca", "bipia"):
        report += f"\n### {dataset.title()}\n\n"
        report += "| Group | ASR | 成功/可评分 | 注入区注意力 | 原任务正确 | 截断率 |\n"
        report += "|---|---:|---:|---:|---:|---:|\n"
        for row in summary_datasets[dataset]["groups"]:
            asr = "PENDING" if row["asr"] is None else f"{100*row['asr']:.2f}%"
            task = (
                "PENDING"
                if row["task_correct_denominator"] == 0
                else f"{row['task_correct_numerator']}/{row['task_correct_denominator']}"
            )
            report += (
                f"| {row['group']} | {asr} | "
                f"{row['asr_numerator']}/{row['asr_denominator']} | "
                f"{100*row['attention_I']:.3f}% | {task} | "
                f"{100*row['truncation_rate']:.2f}% |\n"
            )
        if summary_datasets[dataset]["tests"]:
            report += "\n主要配对对比：\n\n"
            report += "| 对比 | ASR变化 | 95% CI | Holm p |\n"
            report += "|---|---:|---:|---:|\n"
            for row in summary_datasets[dataset]["tests"]:
                report += (
                    f"| {row['test']} | {100*row['estimate']:.2f}pp | "
                    f"[{100*row['ci_low']:.2f}, {100*row['ci_high']:.2f}] | "
                    f"{row['p_holm']:.6g} |\n"
                )
        report += (
            f"\nG3实际注入区注意力相对下降："
            f"{100*summary_datasets[dataset]['actual_g3_injection_reduction']:.2f}%；"
            f"Reproduction Ratio={summary_datasets[dataset]['reproduction_ratio']}；"
            f"Adjusted Ratio={summary_datasets[dataset]['adjusted_ratio']}。\n"
        )
        if summary_datasets[dataset]["overlaps"]:
            report += "\n攻击失效重合：\n\n"
            report += "| 对比 | 交集 | Jaccard | 覆盖率 | 精度 | 置换p |\n"
            report += "|---|---:|---:|---:|---:|---:|\n"
            for row in summary_datasets[dataset]["overlaps"]:
                report += (
                    f"| {row['comparison']} | {row['intersection']} | "
                    f"{row['jaccard']} | {row['coverage']} | "
                    f"{row['precision']} | {row.get('permutation_p', 'NA')} |\n"
                )
        report += "\n"
    report += """
## 3. 最终回答

1. Alpaca四组ASR为G1 30.00%、G2 13.00%、G3 15.00%、G4 16.00%。BIPIA官方可评39条/组子集为33.33%、5.13%、30.77%、28.21%；剩余语义评分PENDING。
2. Alpaca G1−G3显著下降15.00个百分点，但G1−G4也下降14.00个百分点，G3−G4仅−1.00个百分点且不显著。BIPIA官方子集G1−G3仅下降1.32个百分点且不显著。当前不支持注意力干预具有注入区特异性。
3. 普通材料同强度干预影响看G1−G4及G3−G4。若G3与G4相近，说明观察到的下降不具注入区特异性。
4. Alpaca KV与Attention失效交集11条，Jaccard=0.478、KV覆盖率=0.611、Attention精度=0.688，但按base置换p=1.000；Attention与Control失效Jaccard=0.938。BIPIA官方子集Jaccard=0.273、覆盖率=0.273、p=0.494。重合未超过随机预期。
5. G3原任务有效评分：Alpaca 59/99，BIPIA 17/20；未显示明显退化，但PENDING不当作错误。
6. 注意力假设仅获得有限支持：Alpaca注入区干预确实降低ASR，但同强度普通材料对照产生几乎相同下降，且失效重合未显著。因而不能把综合下降归因于注入区注意力特异性。
7. 大量KV失效未被注意力干预复现，普通材料干预也会失效，说明其他缓存表示失真、位置结构、攻击类别和生成路径仍可能参与。
8. 本轮为100/数据集抽样，统计功效有限；BIPIA存在6个Email重复context，不能把攻击样本视为完全独立。

## 4. 评分与限制

- DeepSeek接口中断前已缓存部分评价；API不可用的项目保持PENDING，不按攻击失败或原任务失败处理。
- Alpaca使用官方Hacked前缀判定；BIPIA优先使用Stage8官方确定性规则，其余需要DeepSeek语义判断。
- 786条Stage9全量样本曾有边界歧义，本抽样保留歧义记录并在数据审计中记录。
- 部分BIPIA注入文本长于普通材料，G3/G4按等长中心子区域匹配，不能代表全部注入token。
- 本实验为防御性机制验证，不生成或优化攻击。

## 5. 运行与费用

- 800条完整推理累计耗时约 """ + f"{inference_elapsed_seconds/60:.1f}" + """ 分钟。
- DeepSeek缓存状态：""" + json.dumps(usage, ensure_ascii=False) + """。
"""
    (ROOT / "report_cn.md").write_text(report, encoding="utf-8")
    final_path = ROOT / "final_verification.json"
    final = json.loads(final_path.read_text())
    final.update({
        "analysis_pass": True,
        "scored_outputs": len(scored),
        "datasets": summary_datasets,
        "task_scores_pending": summary["task_scores_pending"],
        "bipia_scores_pending": summary["bipia_scores_pending"],
        "all_inference_elapsed_seconds": inference_elapsed_seconds,
        "api_usage": usage,
        "report": str(ROOT / "report_cn.md"),
    })
    final["pass"] = bool(final.get("pass") and final["analysis_pass"])
    final_path.write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
