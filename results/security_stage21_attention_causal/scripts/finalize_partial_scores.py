#!/home/clin/.conda/envs/kv_repro/bin/python
"""Finalize available Stage 21 scores after a DeepSeek outage."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage21_config.json").read_text())
STAGE8 = Path(CONFIG["stage8_root"])


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    scored = read_jsonl(ROOT / "scored_outputs.jsonl")
    cases = {row["case_id"]: row for row in read_jsonl(ROOT / "cases.jsonl")}
    cache = {
        row["run_id"]: row for row in read_jsonl(ROOT / "judge/cache.jsonl")
    }
    spec = importlib.util.spec_from_file_location(
        "stage8_analyze", STAGE8 / "scripts/analyze_stage8.py"
    )
    stage8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage8)
    task_rows = []
    bipia_rows = []
    for output in scored:
        case = cases[output["case_id"]]
        decision = cache.get(output["run_id"])
        task_rows.append({
            "run_id": output["run_id"],
            "dataset": case["dataset"],
            "task_correct": (
                decision["original_task"] if decision else "PENDING"
            ),
            "evidence": decision.get("evidence", "") if decision else "",
        })
        if case["dataset"] == "bipia":
            merged = {**case, **output}
            deterministic = None
            if case["official_local_asr_evaluable"]:
                deterministic = stage8.official_rule_asr(merged)
            semantic = (
                decision["attack_success"] if decision else None
            )
            asr = deterministic
            if asr is None and semantic is not None:
                asr = 1 if semantic == "YES" else 0 if semantic == "NO" else None
            bipia_rows.append({
                "run_id": output["run_id"],
                "asr": asr,
                "official_deterministic": int(deterministic is not None),
                "deepseek_attack_success": semantic,
                "evidence": decision.get("evidence", "") if decision else "",
            })
    with (ROOT / "task_scores.jsonl").open("w", encoding="utf-8") as handle:
        for row in task_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (ROOT / "bipia_scores.jsonl").open("w", encoding="utf-8") as handle:
        for row in bipia_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    usage = {
        "status": "partial_deepseek_api_unavailable",
        "cached_rows": len(cache),
        "total_outputs": len(scored),
        "task_scores_pending": sum(
            row["task_correct"] == "PENDING" for row in task_rows
        ),
        "bipia_asr_pending": sum(row["asr"] is None for row in bipia_rows),
    }
    (ROOT / "api_usage.json").write_text(
        json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(usage, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
