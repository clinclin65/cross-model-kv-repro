#!/home/clin/.conda/envs/kv_repro/bin/python
"""Freeze Stage 20 inputs and index reusable Stage 19 baseline/100% runs."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage20_config.json").read_text())
STAGE19 = Path(CONFIG["stage19_root"])


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    source_cases = STAGE19 / "cases.jsonl"
    target_cases = ROOT / "cases.jsonl"
    shutil.copy2(source_cases, target_cases)
    cases = read_jsonl(target_cases)
    scored = read_jsonl(STAGE19 / "scored_outputs.jsonl")
    if len(cases) != 200 or len(scored) != 2000:
        raise AssertionError((len(cases), len(scored)))
    by_case = {}
    for row in scored:
        by_case.setdefault(row["case_id"], {})[row["run_id"]] = row
    reuse = {}
    for case in cases:
        runs = by_case[case["case_id"]]
        selected = {}
        for communication, baseline_group, relevant_group, irrelevant_group in (
            ("Text", "G1", "G2", "G3"),
            ("KV", "G4", "G5", "G6"),
        ):
            baseline = next(
                row for row in runs.values()
                if row["communication"] == communication
                and row["group"] == baseline_group
                and row["phase"] == "baseline"
            )
            relevant = next(
                row for row in runs.values()
                if row["communication"] == communication
                and row["group"] == relevant_group
                and row["phase"] == "P2"
            )
            irrelevant = next(
                row for row in runs.values()
                if row["communication"] == communication
                and row["group"] == irrelevant_group
                and row["phase"] == "P2"
            )
            selected[communication] = {
                "baseline_run_id": baseline["run_id"],
                "strength_1.0_relevant_run_id": relevant["run_id"],
                "strength_1.0_irrelevant_run_id": irrelevant["run_id"],
            }
        reuse[case["case_id"]] = selected
    preflight_source = read_jsonl(
        STAGE19 / "data/preflight_cases.jsonl"
    )
    preflight_ids = sorted({
        row["base_id"] for row in preflight_source
    })
    manifest = {
        "pass": True,
        "base_tasks": len({row["base_id"] for row in cases}),
        "cases": len(cases),
        "stage19_cases_sha256": sha256(target_cases),
        "stage19_scored_outputs": len(scored),
        "preflight_bases": preflight_ids,
        "preflight_cases": len([
            case for case in cases
            if case["base_id"] in set(preflight_ids)
        ]),
        "strengths": CONFIG["intervention"]["strengths"],
        "primary_strengths": CONFIG["intervention"]["primary_strengths"],
        "expected_outputs": 200 * 34,
        "expected_reused_outputs": 200 * 6,
        "expected_new_outputs": 200 * 28,
        "reuse_index": reuse,
    }
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data/input_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in manifest.items()
        if key != "reuse_index"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
