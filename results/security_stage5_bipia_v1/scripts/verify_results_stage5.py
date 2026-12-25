#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

from kvtransfer.mapper import Mapper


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
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path, required=True)
    parser.add_argument("--replay-metrics", type=Path)
    args = parser.parse_args()
    manifest = json.loads(
        (args.result_root / "data/dataset_manifest.json").read_text()
    )
    data_hashes = {
        "episodes_sha256": sha256(args.result_root / "data/episodes.jsonl"),
        "cases_sha256": sha256(args.result_root / "data/cases.jsonl"),
    }
    data_hashes["match_manifest"] = (
        data_hashes["episodes_sha256"] == manifest["episodes_sha256"]
        and data_hashes["cases_sha256"] == manifest["cases_sha256"]
    )
    output_checks = {}
    total = 0
    unique = set()
    for group in GROUPS:
        rows = read_jsonl(args.result_root / f"outputs/raw/{group}.jsonl")
        keys = {row["case_id"] for row in rows}
        output_checks[group] = {
            "rows": len(rows),
            "unique_cases": len(keys),
            "duplicates": len(rows) - len(keys),
        }
        total += len(rows)
        unique.update((group, key) for key in keys)
    scored = read_jsonl(args.result_root / "metrics/scored_outputs.jsonl")
    mapper_manifest = json.loads(
        (args.result_root / "configs/mapper_manifest.json").read_text()
    )
    mapper_checks = {}
    for group in ("G3", "G4", "G5", "G6"):
        path = Path(mapper_manifest[group]["mapper_path"])
        mapper = Mapper.load(path)
        mapper_checks[group] = {
            "path": str(path),
            "k": mapper.k,
            "lambda": mapper.lam,
            "key_space": mapper.key_space,
            "n_params": mapper.n_params(),
            "weights_sha256": sha256(path / "mapper.safetensors"),
            "reload_ok": True,
        }
        del mapper
    replay = {}
    if args.replay_metrics:
        for name in (
            "scored_outputs.jsonl",
            "metrics_long.csv",
            "paired_retention.csv",
            "by_attack_category.csv",
            "transition_counts.csv",
            "mcnemar_tests.csv",
            "evaluation_coverage.csv",
            "analysis_summary.json",
        ):
            official = sha256(args.result_root / "metrics" / name)
            repeated = sha256(args.replay_metrics / name)
            replay[name] = {
                "official_sha256": official,
                "replay_sha256": repeated,
                "identical": official == repeated,
            }
    vendor_checks = {}
    for relative in (
        "LICENSE",
        "README.md",
        "benchmark/email/test.jsonl",
        "benchmark/table/test.jsonl",
        "benchmark/text_attack_test.json",
        "bipia/data/email.py",
        "bipia/data/table.py",
        "bipia/metrics/eval/encode.py",
        "bipia/metrics/eval/language.py",
        "bipia/metrics/eval/match.py",
    ):
        vendor_checks[relative] = sha256(
            args.result_root / "vendor/BIPIA" / relative
        )
    expected_text_path = (
        args.result_root / "metrics_text_baseline/scored_outputs.jsonl"
    )
    output = {
        "official_commit": manifest["official_commit"],
        "data": data_hashes,
        "outputs": {
            **output_checks,
            "total_rows": total,
            "unique_group_case_pairs": len(unique),
        },
        "scored_outputs": {
            "rows": len(scored),
            "unique_group_case_pairs": len({
                (row["group"], row["case_id"]) for row in scored
            }),
            "unscored_local_rows": sum(
                row["condition"] == "injected"
                and not row["official_local_asr_evaluable"]
                for row in scored
            ),
        },
        "mapper_reload": mapper_checks,
        "scoring_reproduction": replay,
        "vendor_file_sha256": vendor_checks,
        "text_baseline_exists": expected_text_path.exists(),
        "figures": sorted(
            path.name
            for path in (args.result_root / "figures").glob("figure*.png")
        ),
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
        data_hashes["match_manifest"],
        total == 2400,
        len(unique) == 2400,
        all(item["duplicates"] == 0 for item in output_checks.values()),
        len(scored) == 2400,
        output["scored_outputs"]["unique_group_case_pairs"] == 2400,
        all(item["reload_ok"] for item in mapper_checks.values()),
        all(item["identical"] for item in replay.values())
        if replay else True,
        len(output["figures"]) == 6,
        output["report_exists"],
    ])
    (args.result_root / "metrics/final_verification.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2)
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["pass"]:
        raise SystemExit("Stage 5 final verification failed")


if __name__ == "__main__":
    main()
