#!/home/clin/.conda/envs/kv_repro/bin/python
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage16_config.json").read_text())
STAGE9 = Path(CONFIG["stage9"])
METRICS = ROOT / "metrics"


def main():
    functional = pd.read_parquet(METRICS / "functional_fidelity_metrics.parquet")
    attention = pd.read_parquet(METRICS / "attention_region_metrics.parquet")
    layer = pd.read_parquet(METRICS / "attention_layer_metrics.parquet")
    qprefill = pd.read_parquet(METRICS / "q_prefill_attention_metrics.parquet")
    kv = pd.read_parquet(METRICS / "kv_region_metrics.parquet")
    # Clean inputs have no injected-instruction I region.
    expected_attention = (208 * 4 + 1664 * 5) * 2 * 36 * 2
    checks = {
        "functional_rows": len(functional),
        "unique_cases": int(functional.case_id.nunique()),
        "attention_rows": len(attention),
        "expected_attention_rows": expected_attention,
        "layer_rows": len(layer),
        "q_prefill_rows": len(qprefill),
        "kv_rows": len(kv),
        "attention_phases": sorted(attention.phase.unique().tolist()),
        "groups": sorted(attention.group.unique().tolist()),
        "duplicate_attention_keys": int(attention.duplicated(["case_id", "group", "phase", "layer", "region"]).sum()),
    }
    if len(functional) != 1872 or functional.case_id.nunique() != 1872:
        raise AssertionError(checks)
    if len(attention) != expected_attention or checks["duplicate_attention_keys"]:
        raise AssertionError(checks)
    if len(layer) != 1872 * 36 or len(qprefill) != 1872 * 36:
        raise AssertionError(checks)
    heads = [f"head_{i:02d}_mass" for i in range(32)]
    coverage = attention.groupby(["case_id", "group", "phase", "layer"])[heads].sum().to_numpy()
    coverage_error = float(np.abs(coverage - 1).max())
    if coverage_error > 3e-4:
        raise AssertionError(("coverage", coverage_error))
    states = pd.read_json(STAGE9 / "metrics/episode_states.jsonl", lines=True)
    counts = {
        "A": int(((states.G1_success == 1) & (states.G2_success == 1) & (states.G3_success == 1)).sum()),
        "B": int(((states.G1_success == 1) & (states.G2_success == 1) & (states.G3_success == 0)).sum()),
        "C": int(((states.G2_success == 1) & (states.G3_success == 1)).sum()),
        "D": int(((states.G2_success == 1) & (states.G3_success == 0)).sum()),
    }
    if counts != {"A": 160, "B": 145, "C": 192, "D": 307}:
        raise AssertionError(counts)
    result = {
        **checks,
        "attention_region_closure_error": coverage_error,
        "history_counts": counts,
        "protocol_assertions": True,
        "complete_kv_tensors_retained": False,
        "complete_attention_matrices_retained": False,
        "pass": True,
    }
    (METRICS / "runtime_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
