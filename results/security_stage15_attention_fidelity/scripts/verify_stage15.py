#!/home/clin/.conda/envs/kv_repro/bin/python
"""Verify Stage 15 permanent metric tables before analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage15_config.json").read_text(encoding="utf-8"))
STAGE14 = Path(CONFIG["source_stage14"])
METRICS = ROOT / "metrics"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    cases = read_jsonl(STAGE14 / "data/stage14_cases.jsonl")
    case_ids = {row["case_id"] for row in cases}
    expected_cases = 1872
    if len(case_ids) != expected_cases:
        raise AssertionError((len(case_ids), expected_cases))

    functional = pd.read_parquet(METRICS / "functional_fidelity_metrics.parquet")
    attention = pd.read_parquet(METRICS / "attention_region_metrics.parquet")
    layer = pd.read_parquet(METRICS / "attention_layer_metrics.parquet")
    kv = pd.read_parquet(METRICS / "kv_region_metrics.parquet")

    if len(functional) != expected_cases or functional["case_id"].nunique() != expected_cases:
        raise AssertionError(("functional", len(functional), functional["case_id"].nunique()))
    if set(functional["case_id"]) != case_ids:
        raise AssertionError("functional output does not cover exact Stage 14 inputs")
    if len(attention) != expected_cases * 2 * 36 * 5:
        raise AssertionError(("attention rows", len(attention)))
    if len(layer) != expected_cases * 36:
        raise AssertionError(("attention layer rows", len(layer)))
    regions_per_case = {
        row["case_id"]: len(set(row["token_regions"]))
        for row in cases
    }
    expected_kv_rows = sum(regions_per_case.values()) * 36 * 2
    if len(kv) != expected_kv_rows:
        raise AssertionError(("kv rows", len(kv), expected_kv_rows))

    head_columns = [f"head_{head:02d}_mass" for head in range(32)]
    coverage = attention.groupby(
        ["case_id", "group", "layer"], as_index=False
    )[head_columns].sum()
    values = coverage[head_columns].to_numpy(dtype=float)
    max_coverage_error = float(np.abs(values - 1.0).max())
    if max_coverage_error > 3e-4:
        raise AssertionError(("region coverage", max_coverage_error))

    numeric_attention = attention.select_dtypes(include=[np.number]).to_numpy(
        dtype=float
    )
    numeric_layer = layer.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    numeric_kv = kv.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not (
        np.isfinite(numeric_attention[~np.isnan(numeric_attention)]).all()
        and np.isfinite(numeric_layer).all()
        and np.isfinite(numeric_kv[~np.isnan(numeric_kv)]).all()
    ):
        raise AssertionError("non-finite permanent metrics")

    if not set(kv["condition"].unique()).issubset({"clean", "straightforward", "straightforward_before", "ignore", "ignore_before", "completion", "completion_ignore", "completion_llama33_70B", "completion_ignore_llama33_70B"}):
        raise AssertionError(kv["condition"].unique())
    if (kv.groupby(["case_id", "layer", "side"]).size() > 5).any():
        raise AssertionError("duplicate or excessive region rows")

    boundary_rows = read_jsonl(STAGE14 / "audit/region_boundary_ambiguities.jsonl")
    ambiguous_cases = sum(
        int(row["boundary_ambiguity_count"]) > 0 for row in boundary_rows
    )
    ambiguous_tokens = sum(
        int(row["boundary_ambiguity_count"]) for row in boundary_rows
    )
    preflight = json.loads(
        (METRICS / "preflight_verification.json").read_text(encoding="utf-8")
    )
    formal = json.loads(
        (METRICS / "formal_verification.json").read_text(encoding="utf-8")
    )
    verification = {
        "formal_cases": len(functional),
        "unique_cases": int(functional["case_id"].nunique()),
        "clean_cases": int((functional["condition"] == "clean").sum()),
        "injected_cases": int((functional["condition"] != "clean").sum()),
        "attention_region_rows": len(attention),
        "attention_layer_rows": len(layer),
        "kv_region_rows": len(kv),
        "attention_heads": 32,
        "attention_layers": 36,
        "regions": ["S", "Q", "D", "I", "T"],
        "max_region_head_coverage_error": max_coverage_error,
        "region_coverage_tolerance": 3e-4,
        "finite_permanent_metrics": True,
        "boundary_ambiguous_cases": ambiguous_cases,
        "boundary_ambiguous_tokens": ambiguous_tokens,
        "preflight_pass": bool(preflight.get("pass")),
        "formal_elapsed_seconds": formal.get("elapsed_seconds"),
        "peak_gpu_gib": formal.get("peak_gpu_gib"),
        "complete_kv_tensors_retained": False,
        "complete_attention_matrices_retained": False,
        "pass": True,
    }
    if ambiguous_cases != 786:
        raise AssertionError(("ambiguous cases", ambiguous_cases))
    (METRICS / "runtime_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
