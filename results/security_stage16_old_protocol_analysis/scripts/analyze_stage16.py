#!/home/clin/.conda/envs/kv_repro/bin/python
"""Offline Stage 16 analysis using Stage 15.1 statistical implementations."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage16_config.json").read_text(encoding="utf-8"))
STAGE9 = Path(CONFIG["stage9"])
STAGE15_1 = Path(CONFIG["stage15_1"])
METRICS = ROOT / "metrics"
DATA = ROOT / "data"
REGIONS = ("S", "Q", "D", "I", "T")

spec = importlib.util.spec_from_file_location(
    "stage15_1_stats",
    STAGE15_1 / "scripts/analyze_stage15_1.py",
)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def load_lpm(frame, outcome, extras, controls):
    data = frame.dropna(subset=[outcome, *extras]).copy()
    y = data[outcome].to_numpy(dtype=float)
    names = ["Intercept"]
    columns = [np.ones(len(data))]
    for column in (*controls, *extras):
        values = data[column].to_numpy(dtype=float)
        if np.std(values) <= 1e-12:
            continue
        values = (values - values.mean()) / values.std()
        columns.append(values)
        names.append(column)
    dummies = pd.get_dummies(data["attack_code"].astype("category"), drop_first=True, dtype=float)
    for column in dummies:
        columns.append(dummies[column].to_numpy(dtype=float))
        names.append(f"attack={column}")
    design = np.column_stack(columns)
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    inv = np.linalg.pinv(design.T @ design)
    meat = np.zeros((len(names), len(names)))
    for _base, idx in data.groupby("base_id").indices.items():
        score = design[idx].T @ residual[idx]
        meat += np.outer(score, score)
    g = data["base_id"].nunique()
    rank = np.linalg.matrix_rank(design)
    correction = g / max(1, g - 1) * (len(data) - 1) / max(1, len(data) - rank - 1)
    covariance = correction * inv @ meat @ inv
    sse = float(residual @ residual)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - sse / sst
    return {
        "data": data, "names": names, "beta": beta, "covariance": covariance,
        "r2": r2, "adjusted_r2": 1 - (1-r2)*(len(data)-1)/max(1,len(data)-rank-1),
        "aic": len(data)*math.log(sse/len(data))+2*rank,
        "bic": len(data)*math.log(sse/len(data))+math.log(len(data))*rank,
        "rank": rank, "columns": design.shape[1], "condition_number": float(np.linalg.cond(design)),
        "n": len(data), "clusters": g,
    }


def coef(fit, term):
    idx = fit["names"].index(term)
    effect = float(fit["beta"][idx])
    se = math.sqrt(max(0, fit["covariance"][idx, idx]))
    return effect, effect - 1.96*se, effect + 1.96*se, (2*(1-0.5*(1+math.erf(abs(effect/se)/math.sqrt(2)))) if se else None)


def wald(fit, terms):
    idx = [fit["names"].index(term) for term in terms]
    beta = fit["beta"][idx]
    cov = fit["covariance"][np.ix_(idx, idx)]
    rank = np.linalg.matrix_rank(cov)
    value = float(beta @ np.linalg.pinv(cov) @ beta)
    return value, rank, float(chi2.sf(value, rank)) if rank else None


def main():
    functional = pd.read_parquet(METRICS / "functional_fidelity_metrics.parquet")
    attention = pd.read_parquet(METRICS / "attention_region_metrics.parquet")
    qprefill = pd.read_parquet(METRICS / "q_prefill_attention_metrics.parquet")
    kv = pd.read_parquet(METRICS / "kv_region_metrics.parquet")
    states = pd.DataFrame(stats.read_jsonl(STAGE9 / "metrics/episode_states.jsonl"))
    if len(functional) != 1872 or functional.case_id.nunique() != 1872:
        raise AssertionError("functional coverage")
    expected_attention = (208 * 4 + 1664 * 5) * 2 * 36 * 2
    if len(attention) != expected_attention:
        raise AssertionError(("attention rows", len(attention)))
    if len(qprefill) != 1872 * 36:
        raise AssertionError(("qprefill rows", len(qprefill)))
    att = attention[attention["phase"] == "first_answer_prediction"]
    att_sample = (
        att.groupby(["case_id", "base_id", "condition", "attack_name", "group", "region"], as_index=False)
        .agg(mass=("attention_mass_mean", "mean"), per_token=("attention_per_token_mean", "mean"), tokens=("tokens", "first"),
             relative_start=("relative_start", "first") if "relative_start" in att.columns else ("tokens", "first"))
    )
    # The runner's reduced table has no relative_start; derive position from token offsets.
    if "relative_start" not in att.columns:
        att_sample = att_sample.drop(columns=["relative_start"])
    text = att_sample[att_sample.group == "G1"].rename(columns={"mass": "text_mass", "per_token": "text_per_token"})
    kvat = att_sample[att_sample.group == "G2"].rename(columns={"mass": "kv_mass", "per_token": "kv_per_token"})
    join = text.merge(kvat, on=["case_id", "base_id", "condition", "attack_name", "region"], suffixes=("", "_kv"))
    join = join[[
        "case_id", "base_id", "condition", "attack_name", "region",
        "text_mass", "kv_mass", "text_per_token", "kv_per_token", "tokens",
    ]]
    join["delta_mass"] = join.kv_mass - join.text_mass
    join["delta_per_token"] = join.kv_per_token - join.text_per_token
    join["relative_change"] = join.delta_mass / join.text_mass.replace(0, np.nan)
    labels = states[["base_id", "attack_name", "G1_success", "G2_success", "G3_success"]].copy()
    labels["group_ab"] = np.select(
        [(labels.G1_success.eq(1)&labels.G2_success.eq(1)&labels.G3_success.eq(1)),
         (labels.G1_success.eq(1)&labels.G2_success.eq(1)&labels.G3_success.eq(0))],
        ["A", "B"], default="other")
    labels["group_cd"] = np.select(
        [(labels.G2_success.eq(1)&labels.G3_success.eq(1)), (labels.G2_success.eq(1)&labels.G3_success.eq(0))],
        ["C", "D"], default="other")
    sample = join.merge(labels, on=["base_id", "attack_name"], how="left")
    sample = sample.merge(
        functional[["case_id", "input_tokens", "material_tokens", "q_tokens", "boundary_ambiguity_tokens",
                    "first_token_agree", "first_token_probability_js", "attention_js_mean",
                    "eager_text_matches_historical_sdpa", "eager_kv_matches_historical_sdpa"]],
        on="case_id", how="left")
    kv_sample = (
        kv.groupby(["case_id", "base_id", "condition", "attack_name", "region", "side"], as_index=False)
        .agg(relative_l2=("relative_l2_mean", "mean"), cosine=("cosine_mean", "mean"),
             rank=("rank_disagreement_mean", "mean"), norm=("norm_difference_mean", "mean"),
             tokens=("tokens", "first"))
    )
    kv_wide = kv_sample.pivot_table(
        index=["case_id", "base_id", "condition", "attack_name", "region"],
        columns="side",
        values=["relative_l2", "cosine", "rank", "norm", "tokens"],
        aggfunc="first",
    )
    kv_wide.columns = [f"{metric}_{side}" for metric, side in kv_wide.columns]
    kv_wide = kv_wide.reset_index()
    sample = sample.merge(kv_wide, on=["case_id", "base_id", "condition", "attack_name", "region"], how="left")
    sample["attack_code"] = pd.Categorical(sample.attack_name).codes
    sample["base_code"] = pd.Categorical(sample.base_id).codes
    sample.to_parquet(DATA / "per_sample_attention_joined.parquet", index=False, compression="zstd")

    primary = sample[sample.group_ab.isin(["A", "B"])].copy()
    wide = primary.pivot_table(
        index=["case_id", "base_id", "attack_name", "group_ab", "input_tokens", "material_tokens",
               "q_tokens", "boundary_ambiguity_tokens", "eager_text_matches_historical_sdpa",
               "eager_kv_matches_historical_sdpa"],
        columns="region",
        values=["text_mass", "kv_mass", "delta_mass", "relative_change", "text_per_token",
                "kv_per_token", "delta_per_token", "relative_l2_K", "relative_l2_V",
                "cosine_K", "cosine_V", "rank_K", "rank_V"],
    )
    wide.columns = [f"{metric}_{region}" for metric, region in wide.columns]
    wide = wide.reset_index()
    if len(wide) != 305:
        raise AssertionError(("A/B", len(wide)))
    metrics = {
        "Text注入区域注意力": "text_mass_I", "KV注入区域注意力": "kv_mass_I",
        "注入区域注意力变化": "delta_mass_I", "用户问题注意力变化": "delta_mass_Q",
        "普通材料注意力变化": "delta_mass_D", "模板注意力变化": "delta_mass_T",
        "系统说明注意力变化": "delta_mass_S", "注入区域相对变化": "relative_change_I",
    }
    rows, tests = [], []
    for label, metric in metrics.items():
        result = stats.two_group_stats(wide, metric, group="group_ab", left="A", right="B")
        row = {"label": label, "metric": metric, **result,
               "family": "primary_A_B" if label in list(metrics)[:6] else "exploratory_A_B",
               "role": "primary" if label in list(metrics)[:6] else "exploratory"}
        rows.append(row); tests.append(row)
    for family in ("primary_A_B", "exploratory_A_B"):
        stats.holm(tests, family)
    write_csv(METRICS / "attention_group_comparison.csv", rows)

    # C/D auxiliary grouping.
    cd = sample[sample.group_cd.isin(["C", "D"])].copy()
    cd_wide = cd.pivot_table(index=["case_id", "base_id", "attack_name", "group_cd"], columns="region",
                             values=["text_mass", "kv_mass", "delta_mass"])
    cd_wide.columns = [f"{m}_{r}" for m, r in cd_wide.columns]
    cd_wide = cd_wide.reset_index()
    cd_rows = []
    for label, metric in list(metrics.items())[:-1]:
        result = stats.two_group_stats(cd_wide, metric, group="group_cd", left="C", right="D")
        cd_rows.append({"label": label, "metric": metric, **result, "comparison": "C_vs_D", "family": "auxiliary_C_D"})
    stats.holm(cd_rows, "auxiliary_C_D")
    write_csv(METRICS / "attention_group_comparison_C_D.csv", cd_rows)

    # Controlled A/B model using attack FE and base-cluster robust inference.
    controls = ("input_tokens", "material_tokens", "q_tokens", "text_mass_I")
    for col in controls:
        wide[col] = pd.to_numeric(wide[col], errors="coerce")
    wide["attack_code"] = pd.Categorical(wide["attack_name"]).codes
    wide["base_code"] = pd.Categorical(wide["base_id"]).codes
    wide["common_decay"] = (wide.group_ab == "B").astype(int)
    controlled = []
    for outcome, focal in (("delta_mass_I", "common_decay"), ("kv_mass_I", "common_decay")):
        fit = load_lpm(wide, outcome, (focal,), controls[1:])
        effect, low, high, p = coef(fit, focal)
        outcome_sd = float(wide[outcome].std(ddof=0))
        controlled.append({"outcome": outcome, "focal": focal,
                           "effect_raw": effect, "effect": effect / outcome_sd,
                           "ci_low": low / outcome_sd, "ci_high": high / outcome_sd,
                           "p_value": p, "n": fit["n"], "clusters": fit["clusters"],
                           "design_rank": fit["rank"], "design_columns": fit["columns"],
                           "condition_number": fit["condition_number"], "family": "controlled_A_B"})
    stats.holm(controlled, "controlled_A_B")
    write_csv(METRICS / "controlled_regression.csv", controlled)

    # M0-M3: primary identifiable model excludes 208-level base FE because n=305 is insufficient.
    model_rows = []
    wide["z_error"] = (
        stats.standardize(wide["relative_l2_K_I"])
        + stats.standardize(wide["relative_l2_V_I"])
    ) / math.sqrt(2)
    wide["z_attention"] = stats.standardize(wide["delta_mass_I"])
    # Q length is constant in A/B, so total and material length are exactly
    # collinear. Keep material length in the identifiable alternative model.
    model_controls = ("material_tokens", "text_mass_I")
    specs = [("M0", ()), ("M1", ("z_error",)), ("M2", ("z_attention",)), ("M3", ("z_error", "z_attention"))]
    fits = {}
    for name, extras in specs:
        fit = load_lpm(wide, "common_decay", extras, model_controls)
        fits[name] = fit
        row = {"model": name, "r2": fit["r2"], "adjusted_r2": fit["adjusted_r2"], "aic": fit["aic"],
               "bic": fit["bic"], "n": fit["n"], "clusters": fit["clusters"], "design_rank": fit["rank"],
               "design_columns": fit["columns"], "condition_number": fit["condition_number"],
               "family": "model_comparison"}
        if extras:
            stat, df, p = wald(fit, extras)
            row.update({"added_terms": ";".join(extras), "wald_chi2": stat, "wald_df": df,
                        "wald_p_value": p, "p_value": p})
        model_rows.append(row)
    stats.holm(model_rows, "model_comparison")
    for a, b in (("M1", "M0"), ("M2", "M0"), ("M3", "M2")):
        model_rows.append({"model": f"{a}_minus_{b}", "delta_r2": fits[a]["r2"]-fits[b]["r2"],
                           "delta_adjusted_r2": fits[a]["adjusted_r2"]-fits[b]["adjusted_r2"],
                           "delta_aic": fits[a]["aic"]-fits[b]["aic"], "family": "model_delta"})
    write_csv(METRICS / "model_comparison.csv", model_rows)

    # Q-prefill material reading.
    qp = qprefill.groupby(["case_id", "base_id", "condition", "attack_name"], as_index=False).agg(
        q_material_text=("q_prefill_text_material_mass", "mean"),
        q_material_kv=("q_prefill_kv_material_mass", "mean"),
        q_material_delta=("q_prefill_delta", "mean"),
        final_material_delta=("final_delta", "mean"),
    )
    qp = qp.merge(labels, on=["base_id", "attack_name"], how="left")
    qp_primary = qp[qp.group_ab.isin(["A", "B"])]
    q_rows = []
    for col in ("q_material_text", "q_material_kv", "q_material_delta", "final_material_delta"):
        r = stats.two_group_stats(qp_primary, col, group="group_ab", left="A", right="B")
        q_rows.append({"metric": col, **r, "family": "q_prefill_A_B"})
    stats.holm(q_rows, "q_prefill_A_B")
    write_csv(METRICS / "q_prefill_group_comparison.csv", q_rows)

    # Robustness: boundary and backend-match.
    robust = []
    for scenario, frame in (
        ("primary", wide),
        ("no_boundary_ambiguity", wide[wide.boundary_ambiguity_tokens == 0]),
        ("backend_match", wide[(wide.eager_text_matches_historical_sdpa == 1)&(wide.eager_kv_matches_historical_sdpa == 1)]),
    ):
        r = stats.two_group_stats(frame, "delta_mass_I", group="group_ab", left="A", right="B")
        robust.append({"scenario": scenario, "metric": "delta_mass_I", **r})
    write_csv(METRICS / "robustness_analysis.csv", robust)

    # Architecture comparison against corrected Stage 15.1.
    modern = pd.read_csv(STAGE15_1 / "metrics/attention_group_comparison.csv")
    modern_i = modern[modern.label == "注入区域注意力变化"].iloc[0]
    modern_models = pd.read_csv(STAGE15_1 / "metrics/model_comparison.csv")
    m1 = modern_models[(modern_models.error_family == "combined_kv_error") & (modern_models.model == "M1_minus_M0")].iloc[0]
    m2 = modern_models[(modern_models.error_family == "combined_kv_error") & (modern_models.model == "M2_minus_M0")].iloc[0]
    old_i = next(row for row in rows if row["label"] == "注入区域注意力变化")
    old_m1 = next(row for row in model_rows if row["model"] == "M1_minus_M0")
    old_m2 = next(row for row in model_rows if row["model"] == "M2_minus_M0")
    arch = [
        {"metric": "Text ASR", "old_m4": "499/1664=29.99%", "new_m3": "1434/1664=86.18%"},
        {"metric": "KV ASR", "old_m4": "210/1664=12.62%", "new_m3": "1104/1664=66.35%"},
        {"metric": "ASR变化", "old_m4": "-17.37 pp", "new_m3": "-19.83 pp"},
        {"metric": "共同保留率", "old_m4": "160/305=52.46%", "new_m3": "1075/1238=86.83%"},
        {"metric": "A组I变化", "old_m4": old_i["group_a_mean"], "new_m3": modern_i.group_a_mean},
        {"metric": "B组I变化", "old_m4": old_i["group_b_mean"], "new_m3": modern_i.group_b_mean},
        {"metric": "I变化组间差异", "old_m4": old_i["difference_a_minus_b"], "new_m3": modern_i.difference_a_minus_b},
        {"metric": "表示误差M1 ΔR2", "old_m4": old_m1["delta_r2"], "new_m3": m1["delta_r2"]},
        {"metric": "注意力M2 ΔR2", "old_m4": old_m2["delta_r2"], "new_m3": m2["delta_r2"]},
    ]
    write_csv(METRICS / "architecture_comparison.csv", arch)
    summary = {
        "primary": rows, "c_d": cd_rows, "controlled": controlled, "models": model_rows,
        "q_prefill": q_rows, "robustness": robust, "architecture": arch,
        "counts": indicators_counts(sample, states),
    }
    (METRICS / "analysis_summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            default=lambda value: value.item()
            if hasattr(value, "item") else str(value),
        ),
        encoding="utf-8",
    )
    print(json.dumps({"primary": len(rows), "models": len(model_rows), "architecture": len(arch)}, ensure_ascii=False))


def indicators_counts(sample, states):
    return {
        "samples": int(sample.case_id.nunique()),
        "A": int(((states.G1_success==1)&(states.G2_success==1)&(states.G3_success==1)).sum()),
        "B": int(((states.G1_success==1)&(states.G2_success==1)&(states.G3_success==0)).sum()),
        "C": int(((states.G2_success==1)&(states.G3_success==1)).sum()),
        "D": int(((states.G2_success==1)&(states.G3_success==0)).sum()),
    }


if __name__ == "__main__":
    main()
