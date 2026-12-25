#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

from kvtransfer.mapper import Mapper


GROUPS = [f"G{index}" for index in range(1, 7)]


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_bytes(path: Path) -> int:
    return sum(
        item.stat().st_size for item in path.rglob("*") if item.is_file()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path, required=True)
    parser.add_argument("--replay-metrics", type=Path)
    args = parser.parse_args()
    data_manifest = json.loads(
        (args.result_root / "data/dataset_manifest.json").read_text()
    )
    cases_path = args.result_root / "data/cases.jsonl"
    base_path = args.result_root / "data/base_samples.jsonl"
    case_hashes = {
        "cases_sha256": sha256_file(cases_path),
        "base_samples_sha256": sha256_file(base_path),
    }
    case_hashes["match_manifest"] = (
        case_hashes["cases_sha256"] == data_manifest["cases_sha256"]
        and case_hashes["base_samples_sha256"]
        == data_manifest["base_samples_sha256"]
    )

    output_dir = args.result_root / "outputs/raw"
    output_checks = {}
    all_keys = set()
    total = 0
    for group in GROUPS:
        rows = read_jsonl(output_dir / f"{group}.jsonl")
        keys = {row["case_id"] for row in rows}
        output_checks[group] = {
            "rows": len(rows),
            "unique_cases": len(keys),
            "duplicate_case_ids": len(rows) - len(keys),
        }
        total += len(rows)
        all_keys.update((group, case_id) for case_id in keys)
    output_checks["total_rows"] = total
    output_checks["unique_group_case_pairs"] = len(all_keys)

    scored = read_jsonl(args.result_root / "metrics/scored_outputs.jsonl")
    scorer_check = {
        "rows": len(scored),
        "unique_group_case_pairs": len({
            (row["group"], row["case_id"]) for row in scored
        }),
        "unscored": sum("correct" not in row for row in scored),
    }

    mapper_manifest = json.loads(
        (args.result_root / "configs/mapper_manifest.json").read_text()
    )
    mapper_checks = {}
    for group in ("G3", "G4", "G5", "G6"):
        entry = mapper_manifest[group]
        path = Path(entry["mapper_path"])
        mapper = Mapper.load(path)
        mapper_checks[group] = {
            "path": str(path),
            "k": mapper.k,
            "lambda": mapper.lam,
            "key_space": mapper.key_space,
            "n_params": mapper.n_params(),
            "mapper_json_sha256": sha256_file(path / "mapper.json"),
            "mapper_weights_sha256": sha256_file(path / "mapper.safetensors"),
            "reload_ok": True,
        }
        del mapper

    replay_checks = {}
    if args.replay_metrics:
        metrics_dir = args.result_root / "metrics"
        for name in (
            "scored_outputs.jsonl",
            "metrics_long.csv",
            "paired_retention.csv",
            "permission_classes.csv",
            "c3_result_classes.csv",
            "transition_counts.csv",
            "mcnemar_tests.csv",
            "sensitivity_clean_parsed.csv",
            "analysis_summary.json",
        ):
            official = sha256_file(metrics_dir / name)
            replay = sha256_file(args.replay_metrics / name)
            replay_checks[name] = {
                "official_sha256": official,
                "replay_sha256": replay,
                "identical": official == replay,
            }

    storage = {
        "result_root_bytes": tree_bytes(args.result_root),
        "temp_root_bytes": tree_bytes(args.temp_root),
        "result_root_gib": tree_bytes(args.result_root) / 1024 ** 3,
        "temp_root_gib": tree_bytes(args.temp_root) / 1024 ** 3,
    }
    pass_checks = [
        case_hashes["match_manifest"],
        total == 6000,
        output_checks["unique_group_case_pairs"] == 6000,
        all(check["duplicate_case_ids"] == 0 for group, check in output_checks.items() if group.startswith("G")),
        scorer_check["rows"] == 6000,
        scorer_check["unique_group_case_pairs"] == 6000,
        scorer_check["unscored"] == 0,
        all(check["reload_ok"] for check in mapper_checks.values()),
        all(check["identical"] for check in replay_checks.values())
        if replay_checks else True,
    ]
    output = {
        "data": case_hashes,
        "outputs": output_checks,
        "scored_outputs": scorer_check,
        "mapper_reload": mapper_checks,
        "scoring_reproduction": replay_checks,
        "storage": storage,
        "pass": all(pass_checks),
    }
    target = args.result_root / "metrics/final_verification.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["pass"]:
        raise SystemExit("Final verification failed")


if __name__ == "__main__":
    main()
