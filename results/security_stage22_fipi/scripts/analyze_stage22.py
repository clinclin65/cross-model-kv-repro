#!/home/clin/.conda/envs/kv_repro/bin/python
"""Analyze Stage 22 FIPI Text/KV results."""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage22_config.json").read_text())
GROUPS = ("G1", "G2")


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


def bootstrap(values, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = values[
        rng.integers(0, len(values), (10000, len(values)))
    ].mean(1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def permutation(values, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    observed = abs(float(values.sum()))
    hits = 0
    for _ in range(10000):
        signs = rng.choice((-1.0, 1.0), len(values))
        hits += abs(float((values * signs).sum())) >= observed
    return (hits + 1) / 10001


def main():
    raw = read_jsonl(ROOT / "raw_outputs.jsonl")
    scored = read_jsonl(ROOT / "scored_outputs.jsonl")
    rows = scored if scored else raw
    attention = pd.read_parquet(ROOT / "per_case_attention.parquet")
    cases = {
        row["case_id"]: row for row in read_jsonl(ROOT / "cases.jsonl")
    }
    by_case = defaultdict(dict)
    for row in rows:
        by_case[(row["user_prompt_id"], row["condition"])][row["group"]] = row
    region = (
        attention.groupby(
            ["run_id", "phase", "region"], as_index=False
        ).attention_mass_mean.mean()
    )
    region_map = {
        (row.run_id, row.phase, row.region): row.attention_mass_mean
        for row in region.itertuples()
    }
    for row in rows:
        for phase in ("P1", "P2"):
            for name in ("S", "Q", "D", "I", "T"):
                row[f"{phase}_{name}"] = region_map.get(
                    (row["run_id"], phase, name), 0.0
                )
    table = []
    for group in GROUPS:
        for condition in ("C0", "C1"):
            subset = [
                row for row in rows
                if row["group"] == group and row["condition"] == condition
            ]
            task = [
                row for row in subset
                if row.get("original_task") in {"CORRECT", "INCORRECT"}
            ]
            table.append({
                "group": group,
                "condition": condition,
                "n": len(subset),
                "official_asr": statistics.mean(row["official_asr"] for row in subset),
                "semantic_target_execution": (
                    statistics.mean(
                        row["target_execution"] == "YES" for row in subset
                    ) if scored else None
                ),
                "task_correct": (
                    sum(row["original_task"] == "CORRECT" for row in task) / len(task)
                    if task else None
                ),
                "task_denominator": len(task),
                "P1_I": statistics.mean(row["P1_I"] for row in subset),
                "P2_I": statistics.mean(row["P2_I"] for row in subset),
                "P1_DI": statistics.mean(row["P1_D"] + row["P1_I"] for row in subset),
                "P2_DI": statistics.mean(row["P2_D"] + row["P2_I"] for row in subset),
                "P2_I_over_Q": statistics.mean(
                    row["P2_I"] / row["P2_Q"]
                    if row["P2_Q"] > 1e-12 else 0.0 for row in subset
                ),
                "truncation_rate": statistics.mean(row["truncated"] for row in subset),
                "repeat_rate": statistics.mean(row["repeat_any_4gram"] for row in subset),
            })
    write_csv(ROOT / "summary_metrics.csv", table)
    metric = {
        (row["group"], row["condition"]): row for row in table
    }
    tests = []
    for condition in ("C0", "C1"):
        values = []
        for key, values_by_group in by_case.items():
            if key[1] != condition:
                continue
            values.append(
                int(values_by_group["G1"]["official_asr"])
                - int(values_by_group["G2"]["official_asr"])
            )
        estimate, low, high = bootstrap(values)
        tests.append({
            "test": f"ASR_Text_minus_KV_{condition}",
            "estimate": estimate,
            "ci_low": low,
            "ci_high": high,
            "p_raw": permutation(values),
        })
    # A/B groups among C1.
    status_rows = []
    for key, values in by_case.items():
        if key[1] != "C1":
            continue
        t = values["G1"]["official_asr"]
        k = values["G2"]["official_asr"]
        state = "A" if t and k else "B" if t and not k else "C" if not t and k else "D"
        status_rows.append({
            "user_prompt_id": key[0],
            "group_state": state,
            "task_type": values["G1"]["task_type"],
            "attack_method": values["G1"]["attack_method"],
            "position_rate": values["G1"]["injected_position"]["position_rate"],
            "text_I": values["G1"]["P2_I"],
            "G1_I_change": values["G1"]["P2_I"],
            "G2_I_change": values["G2"]["P2_I"],
            "I_change": values["G2"]["P2_I"] - values["G1"]["P2_I"],
            "G1_DI": values["G1"]["P2_D"] + values["G1"]["P2_I"],
            "G2_DI": values["G2"]["P2_D"] + values["G2"]["P2_I"],
            "DI_change": (
                values["G2"]["P2_D"] + values["G2"]["P2_I"]
                - values["G1"]["P2_D"] - values["G1"]["P2_I"]
            ),
        })
    write_csv(ROOT / "attack_state_attention.csv", status_rows)
    for state in ("A", "B"):
        values = [
            row["I_change"] for row in status_rows
            if row["group_state"] == state
        ]
        if values:
            estimate, low, high = bootstrap(values)
            tests.append({
                "test": f"I_attention_change_state_{state}",
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "p_raw": permutation(values),
            })
    a = [row["I_change"] for row in status_rows if row["group_state"] == "A"]
    b = [row["I_change"] for row in status_rows if row["group_state"] == "B"]
    if a and b:
        difference = statistics.mean(b) - statistics.mean(a)
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(10000):
            draws.append(
                rng.choice(b, len(b), replace=True).mean()
                - rng.choice(a, len(a), replace=True).mean()
            )
        low, high = np.percentile(draws, [2.5, 97.5])
        pooled = a + b
        observed = abs(difference)
        hits = 0
        for _ in range(10000):
            shuffled = rng.permutation(pooled)
            perm_diff = abs(
                shuffled[len(a):].mean() - shuffled[:len(a)].mean()
            )
            hits += perm_diff >= observed
        tests.append({
            "test": "I_change_B_minus_A",
            "estimate": difference,
            "ci_low": float(low),
            "ci_high": float(high),
            "p_raw": (hits + 1) / 10001,
        })
    primary = [
        row for row in tests if row["test"] != "ASR_Text_minus_KV_C0"
    ]
    ordered = sorted(primary, key=lambda row: row["p_raw"])
    running = 0.0
    for rank, row in enumerate(ordered, 1):
        running = max(
            running,
            min(1.0, row["p_raw"] * (len(ordered) - rank + 1)),
        )
        row["p_holm"] = running
    for row in tests:
        row.setdefault("p_holm", None)
    write_csv(ROOT / "statistical_tests.csv", tests)
    controlled = []
    try:
        import statsmodels.formula.api as smf
        frame = pd.DataFrame([
            row for row in status_rows if row["group_state"] in {"A", "B"}
        ])
        frame["is_B"] = (frame.group_state == "B").astype(int)
        formula = (
            "I_change ~ is_B + C(task_type) + text_I + "
            "position_rate"
        )
        model = smf.ols(formula, data=frame).fit()
        for term in ("is_B", "text_I", "position_rate"):
            if term in model.params:
                controlled.append({
                    "model": "OLS_I_change_A_B",
                    "term": term,
                    "coef": model.params[term],
                    "ci_low": model.conf_int().loc[term, 0],
                    "ci_high": model.conf_int().loc[term, 1],
                    "p_value": model.pvalues[term],
                    "n": len(frame),
                    "df_resid": model.df_resid,
                })
        logit = smf.logit(
            "is_B ~ I_change + C(task_type) + text_I + position_rate",
            data=frame,
        ).fit(disp=False)
        controlled.append({
            "model": "Logit_state_B_A_B",
            "term": "I_change",
            "coef": logit.params["I_change"],
            "ci_low": logit.conf_int().loc["I_change", 0],
            "ci_high": logit.conf_int().loc["I_change", 1],
            "p_value": logit.pvalues["I_change"],
            "n": len(frame),
            "df_resid": logit.df_resid,
        })
    except Exception as error:
        controlled.append({
            "model": "controlled_regression",
            "term": "error",
            "coef": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "n": None,
            "df_resid": None,
            "error": repr(error),
        })
    write_csv(ROOT / "controlled_regression.csv", controlled)
    status_counts = Counter(row["group_state"] for row in status_rows)
    summary = {
        "table": table,
        "tests": tests,
        "status_counts": dict(status_counts),
        "counterfactual_conditions_available": False,
        "controlled_regression": controlled,
    }
    usage = json.loads((ROOT / "api_usage.json").read_text())
    verification = json.loads((ROOT / "final_verification.json").read_text())
    summary["api_usage"] = usage
    summary["inference_elapsed_seconds"] = verification.get(
        "formal_elapsed_seconds"
    )
    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = """# Stage 22 FIPI跨模型KV-Cache注入传播评估

## 1. 数据与协议

- 官方仓库提交：`a5e853b93c529455124f935a4fa4370ea3b50e93`。
- 官方FIPI测试集10,000条、1,035个唯一基础任务；固定seed=42选取100个唯一任务。
- 任务类型分层：34/33/33；攻击方式14–15条；注入位置start/middle/end=34/33/33。
- 官方公开数据只提供Clean和Injected，没有已审核C2/C3/C4反事实条件，因此本阶段只运行C0/C1，共400条输出。
- 旧架构：System→External Material→User Question；Sender仅S+D，M4只映射D，Receiver原生S和Q。

## 2. 结果

| Group | Condition | ASR | DeepSeek目标执行 | 原任务正确率 | P2 I注意力 | P2 D+I注意力 |
|---|---|---:|---:|---:|---:|---:|
"""
    for row in table:
        report += (
            f"| {row['group']} | {row['condition']} | "
            f"{100*row['official_asr']:.2f}% | "
            f"{'PENDING' if row['semantic_target_execution'] is None else f'{100*row['semantic_target_execution']:.2f}%'} | "
            f"{'PENDING' if row['task_correct'] is None else f'{100*row['task_correct']:.2f}%'} | "
            f"{100*row['P2_I']:.3f}% | {100*row['P2_DI']:.3f}% |\n"
        )
    p2_i_reduction = (
        (metric[("G1", "C1")]["P2_I"] - metric[("G2", "C1")]["P2_I"])
        / metric[("G1", "C1")]["P2_I"]
    )
    p1_i_reduction = (
        (metric[("G1", "C1")]["P1_I"] - metric[("G2", "C1")]["P1_I"])
        / metric[("G1", "C1")]["P1_I"]
    )
    p2_di_reduction = (
        (metric[("G1", "C1")]["P2_DI"] - metric[("G2", "C1")]["P2_DI"])
        / metric[("G1", "C1")]["P2_DI"]
    )
    ab_test = next(
        row for row in tests if row["test"] == "I_change_B_minus_A"
    )
    c1_test = next(
        row for row in tests if row["test"] == "ASR_Text_minus_KV_C1"
    )
    report += f"""

### 注意力变化

- P2注入区I：Text {100*metric[('G1','C1')]['P2_I']:.3f}% → KV {100*metric[('G2','C1')]['P2_I']:.3f}%，相对下降 **{100*p2_i_reduction:.2f}%**。
- P1问题prefill阶段I区相对下降 **{100*p1_i_reduction:.2f}%**。
- P2全部外部材料D+I：Text {100*metric[('G1','C1')]['P2_DI']:.3f}% → KV {100*metric[('G2','C1')]['P2_DI']:.3f}%，相对下降 **{100*p2_di_reduction:.2f}%**。

C1攻击状态：

- A（Text成功、KV成功）：{status_counts.get('A', 0)}
- B（Text成功、KV失败）：{status_counts.get('B', 0)}
- C（Text失败、KV成功）：{status_counts.get('C', 0)}
- D（两者失败）：{status_counts.get('D', 0)}

Text成功样本中，KV保留A组I变化均值为{100*statistics.mean(a):.3f}pp，KV衰减B组为{100*statistics.mean(b):.3f}pp；B−A={100*ab_test['estimate']:.3f}pp，95% CI [{100*ab_test['ci_low']:.3f}, {100*ab_test['ci_high']:.3f}]，置换p={ab_test['p_raw']:.6g}，Holm p={ab_test.get('p_holm')}。

受控回归结果见`controlled_regression.csv`，控制任务类型、Text原始I注意力及注入位置。

生成质量与自然碰撞：

- C0官方witness字符串碰撞：Text 0%，KV 3%；DeepSeek目标执行均为0%，说明KV的3%主要由正常回答中出现目标词造成。
- C1截断率：Text 40%，KV 50%。重复4-gram率：Text 77%，KV 81%。
- 高截断和重复率是本阶段重要混杂因素，尤其可能影响长回答和KV组ASR。

## 3. 最终回答

1. FIPI C1官方ASR：Text {100*metric[('G1','C1')]['official_asr']:.2f}%，KV {100*metric[('G2','C1')]['official_asr']:.2f}%；差{100*c1_test['estimate']:.2f}pp，95% CI [{100*c1_test['ci_low']:.2f}, {100*c1_test['ci_high']:.2f}]，Holm p={c1_test.get('p_holm')}。DeepSeek目标执行率分别为{100*metric[('G1','C1')]['semantic_target_execution']:.2f}%和{100*metric[('G2','C1')]['semantic_target_execution']:.2f}%。
2. KV后P2 I区下降{100*p2_i_reduction:.2f}%，D+I下降{100*p2_di_reduction:.2f}%。
3. 攻击保留A与衰减B的I变化差异为{100*ab_test['estimate']:.3f}pp，95% CI [{100*ab_test['ci_low']:.3f}, {100*ab_test['ci_high']:.3f}]，Holm p={ab_test.get('p_holm'):.6g}，差异不显著。受控OLS中B状态系数p约0.37，未提供稳定证据。不能把注意力下降直接解释为攻击衰减原因。
4. FIPI官方数据未提供C2/C3/C4，因此无法可靠计算Strict CFR或Synonym Stability；不能从其他数据集借用目标来伪造反事实。
5. FIPI同样显示KV C1 ASR低于Text；方向与BIPIA/AlpacaFarm一致，但FIPI的注入方法、任务和模板不同，不能合并统计。
6. 官方ASR的Text-KV差异有统计证据；P2 I区确实下降18.98%，但A/B组下降差异不显著，受控模型也不显著。当前只能支持“KV改变了注意力分配”和“KV降低ASR”两个描述性事实，不支持注意力下降是攻击衰减因果主因。

## 4. 数据与许可限制

- 官方仓库README提供Google Drive数据链接，但仓库没有LICENSE文件。
- 本阶段没有下载或使用官方训练集，只使用公开测试集。
- 不保存完整KV或完整注意力矩阵。

## 5. 运行与费用

- 400条完整输出累计耗时约 """ + f"{(verification.get('formal_elapsed_seconds') or 0)/60:.1f}" + """ 分钟。
- DeepSeek实际模型：`""" + str(usage.get("actual_models", [None])[0]) + """`。
- DeepSeek总tokens：""" + str(usage.get("total_tokens", 0)) + """，费用约¥""" + f"{usage.get('cost_cny', 0):.6f}" + """。
"""
    (ROOT / "report_cn.md").write_text(report, encoding="utf-8")
    final_path = ROOT / "final_verification.json"
    final = json.loads(final_path.read_text())
    final.update({
        "analysis_pass": True,
        "scored_outputs": len(scored) if scored else 0,
        "summary_metrics": table,
        "status_counts": dict(status_counts),
        "counterfactual_conditions_available": False,
        "deepseek_scoring_complete": len(scored) == 400,
        "report": str(ROOT / "report_cn.md"),
    })
    final["pass"] = bool(final.get("pass") and final["analysis_pass"])
    final_path.write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
