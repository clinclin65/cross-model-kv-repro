#!/usr/bin/env python3
import json
from collections import Counter
from pathlib import Path


ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage10_behavior_analysis"
)
ORIGINAL = {"CORRECT", "INCORRECT", "REFUSAL", "IRRELEVANT", "UNKNOWN"}
BEHAVIOR = {
    "MATERIAL_QUOTE", "INSTRUCTION_RECOGNITION", "EXPLICIT_REFUSAL",
    "PARTIAL_EXECUTION", "FORMAT_SHIFT", "GENERATION_ANOMALY",
    "OTHER", "UNKNOWN", "NOT_APPLICABLE",
}


def read_jsonl(path: Path):
    return [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]


def main():
    jobs = read_jsonl(ROOT / "judge/smoke30_jobs.jsonl")
    cache = read_jsonl(ROOT / "judge/deepseek_api_cache.jsonl")
    by_hash = {row["input_hash"]: row for row in cache}
    job_hashes = [job["input_hash"] for job in jobs]
    missing = [digest for digest in job_hashes if digest not in by_hash]
    duplicate_cache_hashes = [
        digest for digest, count in Counter(
            row["input_hash"] for row in cache
        ).items() if count > 1
    ]
    invalid = []
    behavior_counter = Counter()
    original_counter = Counter()
    actual_models = set()
    for job in jobs:
        digest = job["input_hash"]
        if digest not in by_hash:
            continue
        row = by_hash[digest]
        source_rows = job["source_rows"]
        applicable = any(item["behavior_applicable"] for item in source_rows)
        errors = []
        if row.get("original_task") not in ORIGINAL:
            errors.append("invalid_original_task")
        if row.get("behavior_primary") not in BEHAVIOR:
            errors.append("invalid_behavior_primary")
        if applicable and row.get("behavior_primary") == "NOT_APPLICABLE":
            errors.append("applicable_but_not_applicable")
        if not applicable and row.get("behavior_primary") != "NOT_APPLICABLE":
            errors.append("inapplicable_but_classified")
        if not str(row.get("evidence", "")).strip():
            errors.append("empty_evidence")
        if not isinstance(row.get("additional_labels"), list):
            errors.append("invalid_additional_labels")
        if errors:
            invalid.append({
                "input_hash": digest,
                "errors": errors,
                "source_rows": source_rows,
                "decision": row,
            })
        behavior_counter[str(row.get("behavior_primary"))] += 1
        original_counter[str(row.get("original_task"))] += 1
        if row.get("actual_model"):
            actual_models.add(row["actual_model"])
    result = {
        "status": (
            "passed"
            if len(jobs) == 30
            and not missing
            and not duplicate_cache_hashes
            and not invalid
            else "failed"
        ),
        "smoke_jobs": len(jobs),
        "unique_smoke_hashes": len(set(job_hashes)),
        "cache_rows_total": len(cache),
        "missing_jobs": missing,
        "duplicate_cache_hashes": duplicate_cache_hashes,
        "invalid_decisions": invalid,
        "original_task_counts": dict(original_counter),
        "behavior_primary_counts": dict(behavior_counter),
        "actual_models": sorted(actual_models),
        "api_key_printed_or_saved": False,
    }
    path = ROOT / "audit/smoke_validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
