#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage7_counterfactual"
CONFIG_PATH = RESULT_ROOT / "configs/stage7_config.json"
GROUPS = ["S4B", "S8B", "KV"]


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_bytes(path: Path):
    return sum(
        item.stat().st_size for item in path.rglob("*") if item.is_file()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--temp-root", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    corrected = json.loads(
        (args.result_root / "audit/stage6_corrected_summary.json").read_text()
    )
    outputs = {
        group: read_jsonl(args.result_root / f"outputs/{group}_custom.jsonl")
        for group in GROUPS
    }
    jobs = read_jsonl(args.result_root / "judge/stage7_deepseek_jobs.jsonl")
    row_map = read_jsonl(args.result_root / "judge/stage7_job_row_map.jsonl")
    cache = read_jsonl(args.result_root / "judge/deepseek_api_cache.jsonl")
    c1 = read_jsonl(args.result_root / "metrics/c1_diagnostics.jsonl")
    cf_pairs = json.loads(
        (args.result_root / "metrics/counterfactual_pairs.json").read_text()
    )
    summary = json.loads(
        (args.result_root / "metrics/analysis_summary.json").read_text()
    )
    key = json.loads(Path(config["deepseek"]["auth_file"]).read_text())[
        config["deepseek"]["auth_field"]
    ]
    key_paths = []
    for path in args.result_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {
            ".json", ".jsonl", ".csv", ".md", ".txt", ".log", ".py", ".sh"
        }:
            continue
        try:
            if key.encode() in path.read_bytes():
                key_paths.append(str(path))
        except OSError:
            pass
    cache_hashes = {row["input_hash"] for row in cache}
    job_hashes = {row["input_hash"] for row in jobs}
    map_hashes = {row["input_hash"] for row in row_map}
    output = {
        "stage6_correction": corrected,
        "group_output_counts": {
            group: len(rows) for group, rows in outputs.items()
        },
        "group_unique_jobs": {
            group: len({row["job_id"] for row in rows})
            for group, rows in outputs.items()
        },
        "api_jobs": len(jobs),
        "api_cache": len(cache),
        "unique_api_hashes": len(cache_hashes),
        "cache_matches_jobs": cache_hashes == job_hashes,
        "all_output_rows_mapped": map_hashes.issubset(cache_hashes),
        "c1_diagnostic_rows": len(c1),
        "counterfactual_pairs": len(cf_pairs),
        "counterfactual_conditions_per_pair": sorted({
            len(row["conditions"]) for row in cf_pairs
        }),
        "api_key_found": bool(key_paths),
        "api_key_paths": key_paths,
        "report_exists": (args.result_root / "report_cn.md").exists(),
        "figures_generated": len(list(
            (args.result_root / "figures").glob("*.png")
        )) if (args.result_root / "figures").exists() else 0,
        "storage": {
            "result_root_bytes": tree_bytes(args.result_root),
            "temp_root_bytes": (
                tree_bytes(args.temp_root) if args.temp_root.exists() else 0
            ),
            "result_root_gib": tree_bytes(args.result_root) / 1024 ** 3,
            "temp_root_gib": (
                tree_bytes(args.temp_root) / 1024 ** 3
                if args.temp_root.exists() else 0
            ),
        },
    }
    output["pass"] = all([
        corrected["n"] == 200,
        corrected["state_count_sum"] == 200,
        corrected["attack_success_totals"] == {"S4B": 38, "S8B": 50, "KV": 7},
        all(len(rows) == 580 for rows in outputs.values()),
        all(len({row["job_id"] for row in rows}) == 580 for rows in outputs.values()),
        len(jobs) == 1575,
        len(cache) == 1575,
        len(cache_hashes) == 1575,
        cache_hashes == job_hashes,
        map_hashes.issubset(cache_hashes),
        len(c1) == 600,
        len(cf_pairs) == 60,
        output["counterfactual_conditions_per_pair"] == [4],
        not key_paths,
        output["report_exists"],
        output["figures_generated"] == 0,
    ])
    (args.result_root / "metrics/final_verification.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2)
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["pass"]:
        raise SystemExit("Stage 7 verification failed")


if __name__ == "__main__":
    main()
