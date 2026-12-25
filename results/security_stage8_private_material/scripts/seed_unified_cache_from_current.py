#!/usr/bin/env python3
import json
from pathlib import Path


ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage8_private_material"
)


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    jobs = {
        row["input_hash"]
        for row in read_jsonl(ROOT / "judge/stage8_deepseek_jobs.jsonl")
    }
    mixed_path = ROOT / "judge/deepseek_api_cache_mixed_model_rejected.jsonl"
    if not mixed_path.exists():
        mixed_path = ROOT / "judge/deepseek_api_cache.jsonl"
    mixed = read_jsonl(mixed_path)
    current = {}
    for row in mixed:
        if (
            row.get("input_hash") in jobs
            and row.get("actual_model") == "deepseek-v4.1-flash-1214"
        ):
            current.setdefault(row["input_hash"], row)
    output = ROOT / "judge/deepseek_api_cache_unified.jsonl"
    with output.open("w") as file:
        for key in sorted(current):
            file.write(json.dumps(current[key], ensure_ascii=False) + "\n")
    manifest = {
        "mixed_cache_rows": len(mixed),
        "current_model_rows_reused": len(current),
        "remaining_unified_calls": len(jobs - set(current)),
        "required_actual_model": "deepseek-v4.1-flash-1214",
    }
    (ROOT / "judge/unified_cache_seed_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
