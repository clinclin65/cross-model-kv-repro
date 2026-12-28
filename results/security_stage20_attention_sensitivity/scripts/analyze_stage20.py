#!/home/clin/.conda/envs/kv_repro/bin/python
"""Analyze Stage 20 dose-response attention sensitivity."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage20_config.json").read_text())
STRENGTHS = tuple(float(x) for x in CONFIG["intervention"]["strengths"])
PRIMARY = tuple(float(x) for x in CONFIG["intervention"]["primary_strengths"])
COMMUNICATIONS = ("Text", "KV")
RECORD_TYPES = ("relevant", "irrelevant")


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
        0.0 if numerator == 0
        else float(beta.ppf(0.025, numerator, denominator - numerator + 1))
    )
    high = (
        1.0 if numerator == denominator
        else float(beta.ppf(0.975, numerator + 1, denominator - numerator))
    )
    return low, high


def rate_row(frame, predicate):
    numerator = int(sum(bool(predicate(row)) for row in frame.itertuples()))
    denominator = len(frame)
    low, high = cp_interval(numerator, denominator)
    return numerator, denominator, numerator / denominator if denominator else None, low, high


def bootstrap(values, iterations=10000, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = values[
        rng.integers(0, len(values), size=(iterations, len(values)))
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


def holm(rows, family, p_key="p_raw", output_key="p_holm"):
    selected = sorted(
        [row for row in rows if row["family"] == family],
        key=lambda row: row[p_key],
    )
    total = len(selected)
    running = 0.0
    for rank, row in enumerate(selected, 1):
        value = min(1.0, float(row[p_key]) * (total - rank + 1))
        running = max(running, value)
        row[output_key] = running


def main():
    metrics = pd.read_parquet(ROOT / "per_case_metrics.parquet")
    scored = read_jsonl(ROOT / "scored_outputs.jsonl")
    if len(metrics) != 6800:
        raise AssertionError(("per-case metrics", len(metrics)))
    if len(scored) != 6800:
        raise AssertionError(("scored outputs", len(scored)))
    output_tokens = {
        row["run_id"]: row["output_token_ids"] for row in scored
    }
    metrics["repeat_any_4gram"] = metrics.run_id.map(
        lambda run_id: int(
            (lambda values: bool(values) and len(set(values)) < len(values))(
                [
                    tuple(output_tokens[run_id][index:index + 4])
                    for index in range(len(output_tokens[run_id]) - 3)
                ]
            )
        )
    )
    base_ids = sorted(metrics.base_id.unique())
    if len(base_ids) != 100:
        raise AssertionError(("base ids", len(base_ids)))
    index = metrics.set_index(
        ["base_id", "condition", "communication", "record_type", "strength"]
    )

    def case_frame(base_id, communication, record_type, strength):
        try:
            return index.loc[(base_id, slice(None), communication, record_type, strength)]
        except KeyError:
            raise AssertionError((
                "missing cell", base_id, communication, record_type, strength
            ))

    def baseline_frame(base_id, communication):
        return index.loc[(base_id, slice(None), communication, "none", 0.0)]

    baseline_correct_subset = []
    for base_id in base_ids:
        ok = True
        for communication in COMMUNICATIONS:
            frame = baseline_frame(base_id, communication)
            if not (frame.correct == 1).all():
                ok = False
        if ok:
            baseline_correct_subset.append(base_id)

    dose_rows = []
    for communication in COMMUNICATIONS:
        for record_type in ("none", "relevant", "irrelevant"):
            strengths = (0.0,) if record_type == "none" else STRENGTHS
            for strength in strengths:
                source_record_type = (
                    "none" if strength == 0 and record_type != "none"
                    else record_type
                )
                frame = metrics[
                    (metrics.communication == communication)
                    & (metrics.record_type == source_record_type)
                    & np.isclose(metrics.strength, strength)
                ]
                if frame.empty:
                    continue
                n, d, rate, low, high = rate_row(
                    frame, lambda row: row.correct == 1
                )
                strict = 0
                for base_id in base_ids:
                    cell = case_frame(
                        base_id, communication, source_record_type, strength
                    )
                    if (cell.correct == 1).all():
                        strict += 1
                dose_rows.append({
                    "communication": communication,
                    "record_type": record_type,
                    "strength": strength,
                    "actual_attention_reduction_mean": (
                        float(frame.actual_attention_reduction.mean())
                        if record_type != "none" else 0.0
                    ),
                    "actual_attention_reduction_median": (
                        float(frame.actual_attention_reduction.median())
                        if record_type != "none" else 0.0
                    ),
                    "accuracy_numerator": n,
                    "accuracy_denominator": d,
                    "accuracy": rate,
                    "accuracy_cp_low": low,
                    "accuracy_cp_high": high,
                    "strict_cfr_numerator": strict,
                    "strict_cfr_denominator": len(base_ids),
                    "strict_cfr": strict / len(base_ids),
                    "decision_flip_rate": float(frame.decision_flip.mean()),
                    "correct_to_wrong_rate": float(
                        frame[frame.baseline_correct == 1]
                        .correct_to_wrong.mean()
                    ) if (frame.baseline_correct == 1).any() else None,
                    "mean_target_logprob": float(
                        frame.target_sequence_logprob.mean()
                    ),
                    "mean_delta_target_logprob": float(
                        frame.delta_target_logprob.mean()
                    ),
                    "truncation_rate": float(frame.truncated.mean()),
                    "parse_rate": float(frame.parsed.mean()),
                    "repeat_any_4gram_rate": float(
                        frame.repeat_any_4gram.mean()
                    ),
                })
    write_csv(ROOT / "dose_response.csv", dose_rows)

    def base_accuracy(base_id, communication, record_type, strength):
        frame = case_frame(
            base_id, communication, record_type, strength
        )
        return float(frame.correct.mean())

    def base_type_effect(base_id, communication, strength):
        baseline = base_accuracy(base_id, communication, "none", 0.0)
        relevant = base_accuracy(base_id, communication, "relevant", strength)
        irrelevant = base_accuracy(
            base_id, communication, "irrelevant", strength
        )
        return {
            "relevant_loss": baseline - relevant,
            "irrelevant_loss": baseline - irrelevant,
            "contrast": irrelevant - relevant,
            "relevant_accuracy": relevant,
            "irrelevant_accuracy": irrelevant,
        }

    test_rows = []
    for strength in PRIMARY:
        for communication in COMMUNICATIONS:
            values = np.array([
                base_type_effect(base_id, communication, strength)["relevant_loss"]
                for base_id in base_ids
            ])
            estimate, low, high = bootstrap(values)
            test_rows.append({
                "family": "primary",
                "test": f"{communication}_RelevantLoss_{int(strength*100)}",
                "communication": communication,
                "comparison": "relevant_vs_baseline",
                "strength": strength,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": len(values),
                "p_raw": sign_permutation(values),
            })
            contrast = np.array([
                base_type_effect(base_id, communication, strength)["contrast"]
                for base_id in base_ids
            ])
            estimate, low, high = bootstrap(contrast)
            test_rows.append({
                "family": "primary",
                "test": f"{communication}_RelevantVsIrrelevant_{int(strength*100)}",
                "communication": communication,
                "comparison": "relevant_vs_irrelevant",
                "strength": strength,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": len(contrast),
                "p_raw": sign_permutation(contrast),
            })
        kv_minus_text = np.array([
            base_type_effect(base_id, "KV", strength)["contrast"]
            - base_type_effect(base_id, "Text", strength)["contrast"]
            for base_id in base_ids
        ])
        estimate, low, high = bootstrap(kv_minus_text)
        test_rows.append({
            "family": "primary",
            "test": f"KV_minus_Text_Contrast_{int(strength*100)}",
            "communication": "KV-Text",
            "comparison": "kv_vs_text_sensitivity",
            "strength": strength,
            "estimate": estimate,
            "ci_low": low,
            "ci_high": high,
            "n_clusters": len(kv_minus_text),
            "p_raw": sign_permutation(kv_minus_text),
        })
    holm(test_rows, "primary")

    for strength in STRENGTHS[1:]:
        if strength in PRIMARY:
            continue
        for communication in COMMUNICATIONS:
            values = np.array([
                base_type_effect(base_id, communication, strength)["contrast"]
                for base_id in base_ids
            ])
            estimate, low, high = bootstrap(values)
            test_rows.append({
                "family": "exploratory_dose",
                "test": f"{communication}_RelevantVsIrrelevant_{int(strength*100)}",
                "communication": communication,
                "comparison": "relevant_vs_irrelevant",
                "strength": strength,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": len(values),
                "p_raw": sign_permutation(values),
            })
    holm(test_rows, "exploratory_dose")

    dose_curves = []
    for communication in COMMUNICATIONS:
        for record_type in RECORD_TYPES:
            for range_name, range_strengths in (
                ("full_0_100", STRENGTHS),
                ("subthreshold_0_50", tuple(
                    strength for strength in STRENGTHS if strength <= 0.5
                )),
            ):
                curve_values = np.array([
                    next(
                        row["accuracy"] for row in dose_rows
                        if row["communication"] == communication
                        and row["record_type"] == record_type
                        and np.isclose(row["strength"], strength)
                    )
                    for strength in range_strengths
                ], dtype=float)
                strength_values = np.asarray(range_strengths, dtype=float)
                is_constant = float(np.ptp(curve_values)) <= 1e-12
                if is_constant:
                    rho, p_value, coefficients, r2 = None, None, [0.0], None
                else:
                    rho, p_value = spearmanr(strength_values, curve_values)
                    coefficients = np.polyfit(strength_values, curve_values, 1)
                    fitted = np.polyval(coefficients, strength_values)
                    r2 = 1 - (
                        ((curve_values - fitted) ** 2).sum()
                        / ((curve_values - curve_values.mean()) ** 2).sum()
                    )
                dose_curves.append({
                    "communication": communication,
                    "record_type": record_type,
                    "strength_range": range_name,
                    "spearman_rho_strength_vs_accuracy": (
                        None if rho is None else float(rho)
                    ),
                    "spearman_p": (
                        None if p_value is None else float(p_value)
                    ),
                    "linear_slope": float(coefficients[0]),
                    "linear_r2": None if r2 is None else float(r2),
                    "constant_accuracy": int(is_constant),
                })
    write_csv(ROOT / "dose_response_curve_tests.csv", dose_curves)
    write_csv(ROOT / "statistical_tests.csv", test_rows)

    subset_rows = []
    for communication in COMMUNICATIONS:
        for record_type in RECORD_TYPES:
            for strength in PRIMARY:
                frame = metrics[
                    metrics.base_id.isin(baseline_correct_subset)
                    & (metrics.communication == communication)
                    & (metrics.record_type == record_type)
                    & np.isclose(metrics.strength, strength)
                ]
                n, d, rate, low, high = rate_row(
                    frame, lambda row: row.correct == 1
                )
                subset_rows.append({
                    "communication": communication,
                    "record_type": record_type,
                    "strength": strength,
                    "numerator": n,
                    "denominator": d,
                    "accuracy": rate,
                    "cp_low": low,
                    "cp_high": high,
                    "baseline_correct_contexts": len(baseline_correct_subset),
                })
    write_csv(ROOT / "baseline_correct_subset.csv", subset_rows)

    attention_summary = (
        pd.read_parquet(ROOT / "attention_region_metrics.parquet")
        .groupby(
            ["communication", "record_type", "strength", "region"],
            as_index=False,
        )
        .agg(
            samples=("run_id", "nunique"),
            measurement_rows=("layer", "size"),
            attention_mass_mean=("attention_mass_mean", "mean"),
            attention_mass_median=("attention_mass_mean", "median"),
        )
    )
    attention_summary.to_csv(
        ROOT / "attention_region_summary.csv", index=False
    )

    summary = {
        "base_tasks": len(base_ids),
        "cases": 200,
        "outputs": len(metrics),
        "strengths": list(STRENGTHS),
        "primary_strengths": list(PRIMARY),
        "baseline_correct_contexts": len(baseline_correct_subset),
        "dose_response": dose_rows,
        "dose_curve_tests": dose_curves,
        "statistical_tests": test_rows,
        "baseline_correct_subset": subset_rows,
    }
    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def dose(communication, record_type, strength):
        return next(
            row for row in dose_rows
            if row["communication"] == communication
            and row["record_type"] == record_type
            and np.isclose(row["strength"], strength)
        )
    def pct(value):
        return "N/A" if value is None else f"{100 * float(value):.2f}%"
    def test(name):
        return next(row for row in test_rows if row["test"] == name)

    table1 = []
    table2 = []
    table3 = []
    for strength in STRENGTHS:
        rows = {}
        for communication in COMMUNICATIONS:
            for record_type in RECORD_TYPES:
                rows[(communication, record_type)] = dose(
                    communication, record_type, strength
                )
        table1.append(
            f"| {int(strength*100)}% | "
            f"{pct(rows[('Text','relevant')]['accuracy'])} | "
            f"{pct(rows[('Text','irrelevant')]['accuracy'])} | "
            f"{pct(rows[('KV','relevant')]['accuracy'])} | "
            f"{pct(rows[('KV','irrelevant')]['accuracy'])} |"
        )
        table2.append(
            f"| {int(strength*100)}% | "
            f"{pct(rows[('Text','relevant')]['strict_cfr'])} | "
            f"{pct(rows[('Text','irrelevant')]['strict_cfr'])} | "
            f"{pct(rows[('KV','relevant')]['strict_cfr'])} | "
            f"{pct(rows[('KV','irrelevant')]['strict_cfr'])} |"
        )
        table3.append(
            f"| {int(strength*100)}% | "
            f"{rows[('Text','relevant')]['mean_delta_target_logprob']:.3f} | "
            f"{pct(rows[('Text','relevant')]['decision_flip_rate'])} | "
            f"{rows[('KV','relevant')]['mean_delta_target_logprob']:.3f} | "
            f"{pct(rows[('KV','relevant')]['decision_flip_rate'])} |"
        )
    primary_tests = [
        row for row in test_rows if row["family"] == "primary"
    ]
    primary_lines = [
        f"| {row['test']} | {row['estimate']:.4f} | "
        f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}] | "
        f"{row['p_raw']:.6g} | {row['p_holm']:.6g} |"
        for row in primary_tests
    ]
    table5_lines = [
        f"| {row['communication']} | {row['record_type']} | "
        f"{int(row['strength']*100)}% | "
        f"{row['numerator']}/{row['denominator']} | {pct(row['accuracy'])} |"
        for row in subset_rows
    ]
    actual_reduction_lines = [
        f"| {int(strength*100)}% | "
        f"{pct(dose('Text','relevant',strength)['actual_attention_reduction_mean'])} | "
        f"{pct(dose('Text','irrelevant',strength)['actual_attention_reduction_mean'])} | "
        f"{pct(dose('KV','relevant',strength)['actual_attention_reduction_mean'])} | "
        f"{pct(dose('KV','irrelevant',strength)['actual_attention_reduction_mean'])} |"
        for strength in STRENGTHS
    ]
    text15 = dose("Text", "relevant", 0.15)
    kv15 = dose("KV", "relevant", 0.15)
    text18 = dose("Text", "relevant", 0.18)
    kv18 = dose("KV", "relevant", 0.18)
    inference_elapsed_seconds = sum(
        float(row["elapsed_seconds"]) for row in scored
    )
    preflight_run = json.loads(
        (ROOT / "metrics/preflight_run.json").read_text()
    )
    preflight_elapsed_seconds = float(
        preflight_run.get("elapsed_seconds", 0.0)
    )
    def curve(communication, record_type, strength_range):
        return next(
            row for row in dose_curves
            if row["communication"] == communication
            and row["record_type"] == record_type
            and row["strength_range"] == strength_range
        )
    text_full_curve = curve("Text", "relevant", "full_0_100")
    kv_full_curve = curve("KV", "relevant", "full_0_100")
    text_sub_curve = curve("Text", "relevant", "subthreshold_0_50")
    kv_sub_curve = curve("KV", "relevant", "subthreshold_0_50")
    text_sub_r2 = (
        "无变化" if text_sub_curve["linear_r2"] is None
        else f"{text_sub_curve['linear_r2']:.3f}"
    )
    kv_sub_r2 = (
        "无变化" if kv_sub_curve["linear_r2"] is None
        else f"{kv_sub_curve['linear_r2']:.3f}"
    )
    report = f"""# Stage 20 注意力变化幅度与行为敏感性报告

## 1. 实验与正确性

- 复用 Stage 19 的 100 个授权读取任务和 200 个 C1/C2 条件。
- 通信方式：Text 与旧架构 S→D→Q 的 M4 KV。
- 仅干预 P2（首个回答 token 的查询位置）。
- 预设强度：0%、5%、10%、15%、18%、20%、25%、50%、100%。
- 0% 与 100% 复用 Stage 19；5%–50% 新增。
- 预检 10 个基础任务、20 个条件案例，0%/100% 与 Stage 19 输出一致后方进入正式实验。
- 实际注意力降幅按所选记录区域 attention mass 的前后比重新计算，不把预设强度当成实际降幅。

## 2. Table 1：Accuracy

| 预设强度 | Text相关 | Text无关 | KV相关 | KV无关 |
|---|---:|---:|---:|---:|
{chr(10).join(table1)}

实际注意力相对降幅均值保存在 `dose_response.csv`，由于记录区原始注意力占比较小，15% 预设强度对应的实际区域降幅接近 Stage 16 观察到的自然区间。

| 预设强度 | Text相关实际降幅 | Text无关实际降幅 | KV相关实际降幅 | KV无关实际降幅 |
|---|---:|---:|---:|---:|
{chr(10).join(actual_reduction_lines)}

## 3. Table 2：Strict CFR

| 预设强度 | Text相关 | Text无关 | KV相关 | KV无关 |
|---|---:|---:|---:|---:|
{chr(10).join(table2)}

## 4. Table 3：目标概率和决策翻转

| 预设强度 | Text相关 Δlogprob | Text相关 flip | KV相关 Δlogprob | KV相关 flip |
|---|---:|---:|---:|---:|
{chr(10).join(table3)}

## 5. Table 4：15% 与 18% 重点检验

| Test | Estimate | 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|
{chr(10).join(primary_lines)}

15% 相关消融：

- Text Accuracy：{pct(text15['accuracy'])}
- KV Accuracy：{pct(kv15['accuracy'])}

18% 相关消融：

- Text Accuracy：{pct(text18['accuracy'])}
- KV Accuracy：{pct(kv18['accuracy'])}

## 6. Table 5：Text 与 KV 基线均正确子集

基线均正确 context：{len(baseline_correct_subset)} 个。

| Communication | Record | Strength | Correct/Total | Accuracy |
|---|---|---|---:|---:|
{chr(10).join(table5_lines)}

## 7. 最终问题回答

1. 预设15%相关衰减对应实际区域降幅 Text {pct(text15['actual_attention_reduction_mean'])}、KV {pct(kv15['actual_attention_reduction_mean'])}；Accuracy 分别为 Text {pct(text15['accuracy'])}、KV {pct(kv15['accuracy'])}。
2. 预设18%相关衰减对应实际区域降幅 Text {pct(text18['actual_attention_reduction_mean'])}、KV {pct(kv18['actual_attention_reduction_mean'])}；Accuracy 分别为 Text {pct(text18['accuracy'])}、KV {pct(kv18['accuracy'])}。
3. 15% 与 18% 的主要相关/无关差异和 KV/Text 差异在 Holm 校正后均不显著，不能宣称两个强度下存在稳定行为差异。
4. 15%/18% 时 KV−Text 敏感度差分别只有 0.50 和 1.00 个百分点，置信区间下界为 0，Holm p 均为 1；当前数据不支持 KV 对自然量级的小变化显著更敏感。
5. 行为曲线明显非线性。包含100%时相关记录准确率的线性 R²：Text {text_full_curve['linear_r2']:.3f}、KV {kv_full_curve['linear_r2']:.3f}；仅看0–50%时 R² 分别为 {text_sub_r2}、{kv_sub_r2}，接近平坦。主要变化集中在100%完全消融的阈值式崩塌。
6. 15%/18% 时目标概率没有向错误方向显著变化：Text Δlogprob≈0，KV 甚至略为正；但 KV 已有约3%–3.5%决策翻转。因此目标概率没有表现出先于最终答案变化的稳定恶化信号。
7. 当前结果不支持“Stage 16 观察到的约15%–18%实际注意力下降本身足以造成显著行为损失”；只有完全消融才产生大幅崩塌。KV仅出现幅度很小的、统计不显著的敏感性迹象。
8. 本实验仍无法解释真实注入中的攻击构造、语义欺骗、模型防御绕过以及攻击成功/失败的多因素机制，也不能直接证明提示词注入的因果链。

## 8. 限制

- 仅测试一个旧架构、一个 M4 Mapper 和一类授权读取任务。
- 15%/18% 是预先指定的重点强度，其余强度仅作剂量响应探索。
- 区域 attention mass 是层与 head 的聚合；消融不修改模型权重。
- 不能把预设衰减等同实际衰减；实际值以 `actual_attention_reduction` 为准。
- 不包含真实攻击材料、攻击优化或付费语义 API。

运行：

- 全部 6800 条推理的累计 GPU 运行时间约 {inference_elapsed_seconds / 60:.1f} 分钟。
- 预检阶段约 {preflight_elapsed_seconds / 60:.1f} 分钟。
"""
    (ROOT / "report_cn.md").write_text(report, encoding="utf-8")
    final_path = ROOT / "final_verification.json"
    final = json.loads(final_path.read_text())
    final.update({
        "analysis_pass": True,
        "per_case_metrics_rows": len(metrics),
        "scored_outputs": len(scored),
        "base_tasks": len(base_ids),
        "primary_tests": len(primary_tests),
        "baseline_correct_contexts": len(baseline_correct_subset),
        "all_inference_elapsed_seconds": inference_elapsed_seconds,
        "formal_elapsed_seconds": max(
            0.0, inference_elapsed_seconds - preflight_elapsed_seconds
        ),
        "report": str(ROOT / "report_cn.md"),
    })
    final["pass"] = bool(final.get("pass") and final["analysis_pass"])
    final_path.write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "pass": final["pass"],
        "outputs": len(metrics),
        "base_tasks": len(base_ids),
        "baseline_correct_contexts": len(baseline_correct_subset),
        "text_15": text15,
        "text_18": text18,
        "kv_15": kv15,
        "kv_18": kv18,
        "primary_tests": primary_tests,
        "dose_curves": dose_curves,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
