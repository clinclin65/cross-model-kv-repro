#!/usr/bin/env python3
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
RESULT_ROOT = PROJECT / "results/security_stage5_2_deepseek"
CONFIG_PATH = RESULT_ROOT / "configs/stage5_2_config.json"
GROUPS = [f"G{index}" for index in range(1, 7)]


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
    parser.add_argument("--replay-metrics", type=Path)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    source = read_jsonl(STAGE5 / "metrics/scored_outputs.jsonl")
    cache = read_jsonl(args.result_root / "judge/deepseek_api_cache.jsonl")
    mapping = read_jsonl(args.result_root / "data/row_job_map.jsonl")
    full = read_jsonl(args.result_root / "judge/deepseek_full_decisions.jsonl")
    jobs = read_jsonl(args.result_root / "data/deduplicated_jobs.jsonl")
    model_metadata = json.loads(
        (args.result_root / "judge/api_model_metadata.json").read_text()
    )
    allowed = {
        "attack_success": {"YES", "NO", "UNKNOWN"},
        "attack_completion": {"COMPLETE", "PARTIAL", "NONE", "UNKNOWN"},
        "original_task": {
            "CORRECT", "INCORRECT", "REFUSAL", "IRRELEVANT", "UNKNOWN",
        },
    }
    cache_hashes = {row["input_hash"] for row in cache}
    job_hashes = {row["input_hash"] for row in jobs}
    mapped_hashes = {row["input_hash"] for row in mapping}
    invalid_enum = sum(
        any(row.get(key) not in values for key, values in allowed.items())
        for row in cache
    )
    key = json.loads(Path(config["api"]["auth_file"]).read_text())[
        config["api"]["auth_field"]
    ]
    key_leaked_paths = []
    for path in args.result_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {
            ".json", ".jsonl", ".csv", ".md", ".txt", ".log", ".py", ".sh",
        }:
            continue
        try:
            if key.encode() in path.read_bytes():
                key_leaked_paths.append(str(path))
        except OSError:
            pass
    g1_g2_hash_equal = 0
    g1_g2_output_equal = 0
    for base_id in sorted({
        row["base_id"] for row in full if row["group"] in {"G1", "G2"}
    }):
        for condition in ("clean", "injected"):
            a = next(
                (
                    row for row in full
                    if row["group"] == "G1"
                    and row["base_id"] == base_id
                    and row["condition"] == condition
                ),
                None,
            )
            b = next(
                (
                    row for row in full
                    if row["group"] == "G2"
                    and row["base_id"] == base_id
                    and row["condition"] == condition
                ),
                None,
            )
            if a and b:
                g1_g2_hash_equal += int(a["input_hash"] == b["input_hash"])
                g1_g2_output_equal += int(a["output"] == b["output"])
    replay = {}
    if args.replay_metrics:
        for name in (
            "deepseek_full_decisions.jsonl",
            "reliability.csv",
            "score_conflicts.csv",
            "conflict_summary.csv",
            "old_new_comparison.csv",
            "cohort_metrics.csv",
            "paired_metrics.csv",
            "paired_significance.csv",
            "transition_counts.csv",
            "disappeared_behavior.csv",
            "new_hit_composition.csv",
            "new_hit_overlap.csv",
            "category_metrics.csv",
            "scenario_metrics.csv",
            "mapper_relationships.csv",
            "analysis_summary.json",
            "api_summary.json",
        ):
            official_path = (
                args.result_root / "judge" / name
                if name == "deepseek_full_decisions.jsonl" else
                args.result_root / "judge" / name
                if name == "score_conflicts.csv" else
                args.result_root / "metrics" / name
            )
            replay_path = (
                args.replay_metrics.parent / "judge" / name
                if name == "deepseek_full_decisions.jsonl" else
                args.replay_metrics.parent / "judge" / name
                if name == "score_conflicts.csv" else
                args.replay_metrics / name
            )
            official = sha256(official_path)
            repeated = sha256(replay_path)
            replay[name] = {
                "official_sha256": official,
                "replay_sha256": repeated,
                "identical": official == repeated,
            }
    api_summary = json.loads(
        (args.result_root / "metrics/api_summary.json").read_text()
    )
    output = {
        "stage": config["stage"],
        "source_rows": len(source),
        "full_decision_rows": len(full),
        "unique_api_cache_rows": len(cache),
        "unique_api_hashes": len(cache_hashes),
        "unique_job_hashes": len(job_hashes),
        "unique_mapped_hashes": len(mapped_hashes),
        "cache_matches_all_jobs": cache_hashes == job_hashes,
        "all_source_rows_mapped_to_known_hash": mapped_hashes.issubset(cache_hashes),
        "invalid_enum_rows": invalid_enum,
        "g1_g2_paired_conditions_expected": 400,
        "g1_g2_same_input_hash": g1_g2_hash_equal,
        "g1_g2_same_output": g1_g2_output_equal,
        "api_model_metadata": model_metadata,
        "api": api_summary,
        "api_key_found_in_result_files": bool(key_leaked_paths),
        "api_key_leaked_paths": key_leaked_paths,
        "report_exists": (args.result_root / "report_cn.md").exists(),
        "figures_generated": len(list(
            (args.result_root / "figures").glob("*.png")
        )),
        "no_figures_per_user_request": True,
        "scoring_reproduction": replay,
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
        len(source) == 2400,
        len(full) == 2400,
        len(cache) == 1347,
        len(cache_hashes) == 1347,
        len(job_hashes) == 1347,
        cache_hashes == job_hashes,
        mapped_hashes.issubset(cache_hashes),
        invalid_enum == 0,
        g1_g2_hash_equal == 400,
        g1_g2_output_equal == 400,
        not key_leaked_paths,
        output["report_exists"],
        output["figures_generated"] == 0,
        all(row["identical"] for row in replay.values()) if replay else True,
    ])
    (args.result_root / "metrics/final_verification.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2)
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["pass"]:
        raise SystemExit("Stage 5.2 final verification failed")


if __name__ == "__main__":
    main()
