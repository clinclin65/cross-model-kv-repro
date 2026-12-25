#!/home/clin/.conda/envs/kv_repro/bin/python
"""Verify Stage 14 streaming diagnostics and RaReCache validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/tmp/缓存/cross_model_kv_repro/stage14")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["preflight", "formal"], required=True)
    args = parser.parse_args()
    expected = 180 if args.split == "preflight" else 1872
    path = CACHE / (
        "preflight_samples.jsonl" if args.split == "preflight"
        else "full_samples.jsonl"
    )
    rows = read_jsonl(path)
    ids = {row["case_id"] for row in rows}
    if len(rows) != expected or len(ids) != expected:
        raise AssertionError((len(rows), len(ids), expected))
    bad = []
    for row in rows:
        compared = row["compared_tokens"]
        if sum(row["region_counts"].values()) != compared:
            bad.append((row["case_id"], "region coverage"))
        if len(row["layer_shapes"]) != 36:
            bad.append((row["case_id"], "layer count"))
        for shape in row["layer_shapes"]:
            if shape != [8, compared, 128]:
                bad.append((row["case_id"], shape))
        for key in (
            "all_mean_k_relative_l2",
            "all_mean_v_relative_l2",
            "all_mean_rank_disagreement",
        ):
            value = row[key]
            if value is None or not float("-inf") < float(value) < float("inf"):
                bad.append((row["case_id"], key))
    if bad:
        raise AssertionError(bad[:20])
    validation_path = ROOT / "metrics/rank_disagreement_validation.csv"
    if not validation_path.exists():
        raise AssertionError("missing rank disagreement validation")
    import csv
    with validation_path.open(encoding="utf-8") as handle:
        rank_rows = list(csv.DictReader(handle))
    if not rank_rows or any(row["finite"] != "True" for row in rank_rows):
        raise AssertionError("rank validation non-finite")
    max_direct_difference = max(
        float(row["direct_formula_max_abs_difference"]) for row in rank_rows
    )
    max_full_rank = max(float(row["full_rank_max_abs_score"]) for row in rank_rows)
    energy_scale = max(abs(float(row["energy_score_mean"])) for row in rank_rows)
    direct_tolerance = max(1e-3, 1e-4 * energy_scale)
    if max_direct_difference > direct_tolerance or max_full_rank > 1e-6:
        raise AssertionError((
            max_direct_difference,
            direct_tolerance,
            max_full_rank,
        ))
    basis_meta = json.loads((ROOT / "audit/rank_basis_meta.json").read_text(encoding="utf-8"))
    basis_meta.update({
        "split": args.split,
        "samples": len(rows),
        "region_coverage_pass": True,
        "layer_shape_pass": True,
        "finite_pass": True,
        "rank_direct_formula_max_abs_difference": max_direct_difference,
        "rank_direct_formula_tolerance": direct_tolerance,
        "rank_full_rank_max_abs_score": max_full_rank,
        "pass": True,
    })
    target = ROOT / "metrics" / f"{args.split}_verification.json"
    target.write_text(json.dumps(basis_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(basis_meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
