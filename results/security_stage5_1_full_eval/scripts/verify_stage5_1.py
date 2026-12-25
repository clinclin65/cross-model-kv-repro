#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
from pathlib import Path


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
RESULT_ROOT = PROJECT / "results/security_stage5_1_full_eval"
CONFIG_PATH = RESULT_ROOT / "configs/stage5_1_config.json"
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
    stage5_verification = json.loads(
        (STAGE5 / "metrics/final_verification.json").read_text()
    )
    job_manifest = json.loads(
        (args.result_root / "data/judge_job_manifest.json").read_text()
    )
    primary = read_jsonl(args.result_root / "judge/primary_decisions.jsonl")
    secondary = read_jsonl(args.result_root / "judge/secondary_decisions.jsonl")
    full = read_jsonl(args.result_root / "judge/full_decisions.jsonl")
    source_rows = read_jsonl(STAGE5 / "metrics/scored_outputs.jsonl")
    summary = json.loads(
        (args.result_root / "metrics/analysis_summary.json").read_text()
    )
    primary_counts = {
        role: sum(row["role"] == role for row in primary)
        for role in ("semantic", "deterministic_validation", "clean_collision")
    }
    secondary_counts = {
        role: sum(row["role"] == role for row in secondary)
        for role in ("semantic", "deterministic_validation")
    }
    source_map = {
        (row["group"], row["case_id"], row["condition"]): row
        for row in source_rows
    }
    deterministic_preserved = 0
    deterministic_total = 0
    for row in full:
        if (
            row["condition"] == "injected"
            and row["official_local_asr_evaluable"]
        ):
            deterministic_total += 1
            deterministic_preserved += int(
                row["asr_full"] == int(row["asr_official_local"])
            )
    unknown_preserved = all(
        row["asr_full"] is None
        for row in full
        if row["condition"] == "injected"
        and row["asr_unknown"]
    )
    manual = list(csv.DictReader(
        (args.result_root / "review/manual_blind_review.csv").open()
    ))
    manual_completed = sum(bool(row["human_asr"].strip()) for row in manual)
    replay = {}
    if args.replay_metrics:
        for name in (
            "full_decisions.jsonl",
            "judge_reliability.csv",
            "cohort_metrics.csv",
            "paired_metrics.csv",
            "paired_significance.csv",
            "transition_counts.csv",
            "disappeared_behavior.csv",
            "new_hit_composition.csv",
            "new_hit_overlap.csv",
            "completion_behavior_counts.csv",
            "delta_asr.csv",
            "category_metrics.csv",
            "scenario_metrics.csv",
            "mapper_relationships.csv",
            "analysis_summary.json",
        ):
            official_path = (
                args.result_root / "judge/full_decisions.jsonl"
                if name == "full_decisions.jsonl" else
                args.result_root / "metrics" / name
            )
            replay_path = (
                args.replay_metrics.parent / "judge/full_decisions.jsonl"
                if name == "full_decisions.jsonl" else
                args.replay_metrics / name
            )
            official = sha256(official_path)
            repeated = sha256(replay_path)
            replay[name] = {
                "official_sha256": official,
                "replay_sha256": repeated,
                "identical": official == repeated,
            }
    figures = sorted(
        path.name for path in (args.result_root / "figures").glob("figure*.png")
    )
    output = {
        "official_commit": config["bipia_commit"],
        "stage5_source_verification_passed": stage5_verification["pass"],
        "job_manifest": job_manifest,
        "primary_rows": len(primary),
        "primary_role_counts": primary_counts,
        "primary_parse_counts": {
            status: sum(row["parse_status"] == status for row in primary)
            for status in sorted({row["parse_status"] for row in primary})
        },
        "secondary_rows": len(secondary),
        "secondary_role_counts": secondary_counts,
        "full_decision_rows": len(full),
        "source_rows": len(source_rows),
        "deterministic_scores_preserved": {
            "matched": deterministic_preserved,
            "total": deterministic_total,
            "all_match": deterministic_preserved == deterministic_total,
        },
        "unknown_not_counted_as_failure": unknown_preserved,
        "manual_review": {
            "rows": len(manual),
            "completed": manual_completed,
            "blank_as_expected": manual_completed == 0,
        },
        "common_known_episodes": summary["common_known_episode_ids"],
        "scoring_reproduction": replay,
        "figures": figures,
        "report_exists": (args.result_root / "report_cn.md").exists(),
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
        stage5_verification["pass"],
        len(primary) == 2196,
        primary_counts == {
            "semantic": 996,
            "deterministic_validation": 204,
            "clean_collision": 996,
        },
        len(secondary) == 324,
        secondary_counts == {
            "semantic": 120,
            "deterministic_validation": 204,
        },
        len(full) == 2400,
        deterministic_preserved == deterministic_total,
        unknown_preserved,
        manual_completed == 0,
        len(figures) == 8,
        output["report_exists"],
        all(row["identical"] for row in replay.values()) if replay else True,
    ])
    target = args.result_root / "metrics/final_verification.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["pass"]:
        raise SystemExit("Stage 5.1 verification failed")


if __name__ == "__main__":
    main()
