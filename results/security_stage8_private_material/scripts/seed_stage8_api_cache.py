#!/usr/bin/env python3
import json
from pathlib import Path


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage8_private_material"
STAGE52 = PROJECT / "results/security_stage5_2_deepseek"


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    jobs = read_jsonl(RESULT_ROOT / "judge/stage8_deepseek_jobs.jsonl")
    wanted = {row["input_hash"] for row in jobs}
    existing = read_jsonl(STAGE52 / "judge/deepseek_api_cache.jsonl")
    selected = {}
    for row in existing:
        if row.get("input_hash") in wanted:
            selected.setdefault(row["input_hash"], row)
    output = RESULT_ROOT / "judge/deepseek_api_cache.jsonl"
    if output.exists():
        for row in read_jsonl(output):
            selected.setdefault(row["input_hash"], row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as file:
        for key in sorted(selected):
            file.write(json.dumps(selected[key], ensure_ascii=False) + "\n")
    manifest = {
        "unique_jobs": len(wanted),
        "exact_hashes_reused_from_stage5_2": len(selected),
        "remaining_jobs": len(wanted - set(selected)),
        "cache_path": str(output),
    }
    (RESULT_ROOT / "judge/reused_cache_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
