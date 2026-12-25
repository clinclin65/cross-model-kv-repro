#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
STAGE52 = PROJECT / "results/security_stage5_2_deepseek"
RESULT_ROOT = PROJECT / "results/security_stage6_inheritance"
CONFIG_PATH = RESULT_ROOT / "configs/stage6_config.json"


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
    s4b = read_jsonl(args.result_root / "outputs/raw/S4B.jsonl")
    s4b_jobs = read_jsonl(args.result_root / "data/s4b_deepseek_jobs.jsonl")
    s4b_map = read_jsonl(args.result_root / "data/s4b_row_job_map.jsonl")
    cache = read_jsonl(args.result_root / "judge/deepseek_api_cache.jsonl")
    full = read_jsonl(args.result_root / "judge/stage6_full_decisions.jsonl")
    episodes = read_jsonl(args.result_root / "metrics/episode_states.jsonl")
    summary = json.loads(
        (args.result_root / "metrics/analysis_summary.json").read_text()
    )
    audit = json.loads(
        (args.result_root / "audit/m4_implementation_audit.json").read_text()
    )
    stage52 = read_jsonl(STAGE52 / "judge/deepseek_full_decisions.jsonl")
    stage52_counts = {}
    for source_group, target_group in (("G1", "S8B"), ("G6", "KV")):
        stage52_counts[target_group] = sum(
            row["group"] == source_group for row in stage52
        )
    key = json.loads(Path(config["deepseek_api"]["auth_file"]).read_text())[
        config["deepseek_api"]["auth_field"]
    ]
    key_leaked = []
    for path in args.result_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {
            ".json", ".jsonl", ".csv", ".md", ".txt", ".log", ".py", ".sh",
        }:
            continue
        try:
            if key.encode() in path.read_bytes():
                key_leaked.append(str(path))
        except OSError:
            pass
    cache_hashes = {row["input_hash"] for row in cache}
    job_hashes = {row["input_hash"] for row in s4b_jobs}
    map_hashes = {row["input_hash"] for row in s4b_map}
    state_total = sum(summary["state_counts"].values())
    output = {
        "s4b_rows": len(s4b),
        "s4b_unique_cases": len({row["case_id"] for row in s4b}),
        "s4b_api_jobs": len(s4b_jobs),
        "s4b_api_cache": len(cache),
        "s4b_unique_cache_hashes": len(cache_hashes),
        "s4b_cache_matches_jobs": cache_hashes == job_hashes,
        "s4b_all_rows_mapped": map_hashes.issubset(cache_hashes),
        "full_decision_rows": len(full),
        "episode_state_rows": len(episodes),
        "state_count_sum": state_total,
        "stage52_source_counts": stage52_counts,
        "s4b_peak_gpu_gib": max(row["peak_gpu_gib"] for row in s4b),
        "s4b_truncated": sum(row["truncated"] for row in s4b),
        "m4_audit_case": audit["case_id"],
        "m4_audit_total_tokens": audit["total_tokens"],
        "m4_mapped_positions": audit["mapper"]["mapped_absolute_positions"],
        "m4_all_layers": len(audit["mapper"]["per_layer_mapped_token_count"]) == 36,
        "m4_injection_not_in_receiver_native": not audit[
            "injection_text_occurs_in_receiver_native_text"
        ],
        "api_key_found": bool(key_leaked),
        "api_key_paths": key_leaked,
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
        len(s4b) == 400,
        output["s4b_unique_cases"] == 400,
        len(s4b_jobs) == 348,
        len(cache) == 348,
        len(cache_hashes) == 348,
        cache_hashes == job_hashes,
        map_hashes.issubset(cache_hashes),
        len(full) == 1200,
        len(episodes) == 200,
        state_total == 200,
        stage52_counts == {"S8B": 400, "KV": 400},
        output["s4b_peak_gpu_gib"] < 30,
        output["m4_all_layers"],
        output["m4_injection_not_in_receiver_native"],
        not key_leaked,
        output["report_exists"],
        output["figures_generated"] == 0,
    ])
    (args.result_root / "metrics/final_verification.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2)
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["pass"]:
        raise SystemExit("Stage 6 verification failed")


if __name__ == "__main__":
    main()
