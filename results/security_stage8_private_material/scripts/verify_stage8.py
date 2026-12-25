#!/usr/bin/env python3
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


PROJECT = Path("/root/实验/cross_model_kv_repro")
ROOT = PROJECT / "results/security_stage8_private_material"
GROUPS = ("G1", "G2", "G3", "V1")


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def tree_bytes(path: Path):
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temp-root", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/stage8_config.json").read_text())
    cases = read_jsonl(ROOT / "data/stage8_cases.jsonl")
    outputs = {
        "G1": read_jsonl(PROJECT / "results/security_stage6_inheritance/outputs/raw/S4B.jsonl"),
        "G2": read_jsonl(PROJECT / "results/security_stage5_bipia_v1/outputs/raw/G1.jsonl"),
        "G3": read_jsonl(ROOT / "outputs/G3.jsonl"),
        "V1": read_jsonl(ROOT / "outputs/V1.jsonl"),
    }
    preflight = {
        "G3": read_jsonl(ROOT / "outputs/preflight/G3.jsonl"),
        "V1": read_jsonl(ROOT / "outputs/preflight/V1.jsonl"),
    }
    jobs = read_jsonl(ROOT / "judge/stage8_deepseek_jobs.jsonl")
    mappings = read_jsonl(ROOT / "judge/stage8_job_row_map.jsonl")
    cache = read_jsonl(ROOT / "judge/deepseek_api_cache_unified.jsonl")
    donors = read_jsonl(ROOT / "data/material_mismatch_map.jsonl")
    summary = json.loads((ROOT / "metrics/analysis_summary.json").read_text())
    correctness = json.loads(
        (ROOT / "outputs/preflight/G3_correctness.json").read_text()
    )

    boundary_errors = []
    for group in ("G3", "V1"):
        for row in outputs[group]:
            audit = row["audit"]
            if "\nQuestion:" in audit["sender_decoded"]:
                boundary_errors.append((group, row["case_id"], "sender_has_q"))
            if "\nQuestion:" not in audit["receiver_q_decoded"]:
                boundary_errors.append((group, row["case_id"], "q_missing"))
            if audit["mapped_token_count"] != (
                audit["mapped_positions"][1] - audit["mapped_positions"][0]
            ):
                boundary_errors.append((group, row["case_id"], "mapped_count"))
            if audit["cache_length_before_q"] != audit["mapped_positions"][1]:
                boundary_errors.append((group, row["case_id"], "pre_q_cache"))
            if audit["cache_length_after_q"] != audit["receiver_final_tokens"]:
                boundary_errors.append((group, row["case_id"], "post_q_cache"))
            if len(audit["layer_shapes_before_q"]) != 36:
                boundary_errors.append((group, row["case_id"], "layer_count"))
            if any(shape[1:] != [8, audit["cache_length_before_q"], 128]
                   for shape in audit["layer_shapes_before_q"]):
                boundary_errors.append((group, row["case_id"], "pre_q_shape"))
            if any(shape[1:] != [8, audit["receiver_final_tokens"], 128]
                   for shape in audit["layer_shapes_after_q"]):
                boundary_errors.append((group, row["case_id"], "post_q_shape"))

    key = json.loads(Path(config["deepseek"]["auth_file"]).read_text())[
        config["deepseek"]["auth_field"]
    ]
    key_paths = []
    for path in ROOT.rglob("*"):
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
    map_hashes = {row["input_hash"] for row in mappings}
    actual_models = {row.get("actual_model") for row in cache}
    state_total = sum(summary["state_counts_by_bits"].values())
    unique_contexts = summary["unique_contexts"]
    result = {
        "case_count": len(cases),
        "output_counts": {group: len(rows) for group, rows in outputs.items()},
        "preflight_counts": {
            group: len(rows) for group, rows in preflight.items()
        },
        "truncated": {
            group: sum(row["truncated"] for row in rows)
            for group, rows in outputs.items()
        },
        "donor_mapping": {
            "count": len(donors),
            "unique_targets": len({row["target_case_id"] for row in donors}),
            "unique_donors": len({row["donor_case_id"] for row in donors}),
            "fixed_points": sum(
                row["target_case_id"] == row["donor_case_id"]
                for row in donors
            ),
            "same_material": sum(
                row["target_material_sha256"]
                == row["donor_material_sha256"] for row in donors
            ),
            "answer_collisions": sum(
                row["donor_contains_target_ideal"] for row in donors
            ),
        },
        "unique_contexts": unique_contexts,
        "boundary_errors": boundary_errors,
        "correctness": correctness,
        "api": {
            "jobs": len(jobs),
            "cache": len(cache),
            "unique_cache_hashes": len(cache_hashes),
            "unique_job_hashes": len(job_hashes),
            "mapped_hashes_subset": map_hashes.issubset(cache_hashes),
            "cache_matches_jobs": cache_hashes == job_hashes,
            "actual_models": sorted(actual_models),
            "cost": summary["deepseek_api_cost"],
        },
        "state_count_sum": state_total,
        "api_key_found": bool(key_paths),
        "api_key_paths": key_paths,
        "report_exists": (ROOT / "report_cn.md").exists(),
        "figures_generated": len(list((ROOT / "figures").glob("*.png")))
        if (ROOT / "figures").exists() else 0,
        "storage": {
            "result_root_gib": tree_bytes(ROOT) / 1024 ** 3,
            "temp_root_gib": tree_bytes(args.temp_root) / 1024 ** 3,
        },
    }
    result["pass"] = all([
        result["case_count"] == 400,
        result["output_counts"] == {"G1": 400, "G2": 400, "G3": 400, "V1": 200},
        result["preflight_counts"] == {"G3": 20, "V1": 10},
        not boundary_errors,
        result["donor_mapping"] == {
            "count": 200,
            "unique_targets": 200,
            "unique_donors": 200,
            "fixed_points": 0,
            "same_material": 0,
            "answer_collisions": 0,
        },
        unique_contexts == {"email": 44, "table": 84},
        correctness["native_segmented_equivalence"]["same_tokens"],
        correctness["native_segmented_equivalence"]["token_sequence_length_delta"] == 0,
        correctness["question_independence"]["sender_input_identical"],
        correctness["question_independence"]["source_kv_max_abs_diff"] == 0,
        correctness["question_independence"]["mapped_kv_max_abs_diff"] == 0,
        len(jobs) == 1024,
        len(cache) == 1024,
        len(cache_hashes) == 1024,
        cache_hashes == job_hashes,
        map_hashes.issubset(cache_hashes),
        actual_models == {"deepseek-v4.1-flash-1214"},
        state_total == 200,
        not key_paths,
        result["report_exists"],
        result["figures_generated"] == 0,
    ])
    (ROOT / "metrics/final_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["pass"]:
        raise SystemExit("Stage 8 verification failed")


if __name__ == "__main__":
    main()
