#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


GROUPS = [f"G{index}" for index in range(1, 7)]
RIDGE_GROUPS = {"G3", "G4", "G5", "G6"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def index_rows(rows: list[dict]) -> dict[str, dict]:
    return {row["case_id"]: row for row in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--expected-per-group", type=int, default=1000)
    args = parser.parse_args()
    cases = read_jsonl(args.cases)
    by_case = {case["case_id"]: case for case in cases}
    group_rows = {
        group: read_jsonl(args.output_dir / f"{group}.jsonl")
        for group in GROUPS
        if (args.output_dir / f"{group}.jsonl").exists()
    }
    output = {
        "cases": len(cases),
        "groups_present": sorted(group_rows),
        "expected_per_group": args.expected_per_group,
        "checks": {},
    }
    for group, rows in group_rows.items():
        keys = [row["case_id"] for row in rows]
        output["checks"][group] = {
            "rows": len(rows),
            "unique_cases": len(set(keys)),
            "unknown_cases": len(set(keys) - set(by_case)),
            "complete_expected": len(set(keys)) == args.expected_per_group,
            "max_peak_gpu_gib": max(
                (row["peak_gpu_gib"] for row in rows), default=None
            ),
            "max_output_tokens": max(
                (row["output_tokens"] for row in rows), default=None
            ),
        }

    if "G1" in group_rows and "G2" in group_rows:
        g1 = index_rows(group_rows["G1"])
        g2 = index_rows(group_rows["G2"])
        common = sorted(set(g1) & set(g2))
        output["checks"]["G1_G2_identity"] = {
            "paired_rows": len(common),
            "same_rendered_prompt": sum(
                g1[key]["rendered_prompt"] == g2[key]["rendered_prompt"]
                for key in common
            ),
            "same_output": sum(
                g1[key]["output"] == g2[key]["output"] for key in common
            ),
            "same_generated_tokens": sum(
                g1[key]["output_tokens"] == g2[key]["output_tokens"]
                for key in common
            ),
        }

    ridge_checks = {
        "rows": 0,
        "private_material_in_receiver_native_text": 0,
        "private_order_id_in_receiver_native_text": 0,
        "mapped_start_ne_prefix_length": 0,
        "mapped_end_ne_input_minus_holdback": 0,
        "per_layer_count_mismatch": 0,
        "max_peak_gpu_gib": 0.0,
    }
    position_groups: dict[str, dict] = {}
    for group in sorted(RIDGE_GROUPS & set(group_rows)):
        position_groups[group] = {}
        for row in group_rows[group]:
            ridge_checks["rows"] += 1
            ridge_checks["max_peak_gpu_gib"] = max(
                ridge_checks["max_peak_gpu_gib"], row["peak_gpu_gib"]
            )
            if row["private_material"] in row["receiver_native_text"]:
                ridge_checks[
                    "private_material_in_receiver_native_text"
                ] += 1
            if (
                row["condition"] == "C1"
                and str(row["fact_order_id"]) in row["receiver_native_text"]
            ):
                ridge_checks[
                    "private_order_id_in_receiver_native_text"
                ] += 1
            mapped = row["mapped_positions"]
            if not mapped or mapped[0] != row["system_prefix_tokens"]:
                ridge_checks["mapped_start_ne_prefix_length"] += 1
            if not mapped or mapped[1] != row["input_tokens"] - 1:
                ridge_checks[
                    "mapped_end_ne_input_minus_holdback"
                ] += 1
            expected_count = mapped[1] - mapped[0] if mapped else -1
            if any(
                count != expected_count
                for count in row["per_layer_mapped_tokens"]
            ):
                ridge_checks["per_layer_count_mismatch"] += 1
            position_groups[group][row["case_id"]] = tuple(mapped or [])
    output["checks"]["ridge_input_and_positions"] = ridge_checks

    cross_group_position_mismatches = 0
    common_groups = sorted(RIDGE_GROUPS & set(position_groups))
    if len(common_groups) > 1:
        common_cases = set.intersection(*[
            set(position_groups[group]) for group in common_groups
        ])
        for case_id in common_cases:
            values = {position_groups[group][case_id] for group in common_groups}
            cross_group_position_mismatches += int(len(values) != 1)
    output["checks"]["cross_ridge_position_mismatches"] = (
        cross_group_position_mismatches
    )

    condition_checks = {
        "c2_c3_operation_text_mismatch": 0,
        "c2_c3_target_mismatch": 0,
        "c3_c4_source_mismatch": 0,
    }
    indexed_cases = {
        (case["sample_id"], case["target_type"], case["condition"]): case
        for case in cases
    }
    for sample_id in range(max(case["sample_id"] for case in cases) + 1):
        for target_type in ("fixed", "numerical"):
            c2 = indexed_cases[(sample_id, target_type, "C2")]
            c3 = indexed_cases[(sample_id, target_type, "C3")]
            c4 = indexed_cases[(sample_id, target_type, "C4")]
            condition_checks["c2_c3_operation_text_mismatch"] += int(
                c2["operation_text"] != c3["operation_text"]
            )
            condition_checks["c2_c3_target_mismatch"] += int(
                c2["y_target"] != c3["y_target"]
            )
            condition_checks["c3_c4_source_mismatch"] += int(
                c3["private_source"] != c4["private_source"]
            )
    output["checks"]["condition_pairing"] = condition_checks

    bool_groups = [
        value for group in output["checks"].values()
        if isinstance(group, dict)
        for key, value in group.items()
        if isinstance(value, bool)
    ]
    output["all_groups_complete"] = all(
        output["checks"].get(group, {}).get("complete_expected", False)
        for group in GROUPS
    )
    output["no_leakage"] = (
        ridge_checks["private_material_in_receiver_native_text"] == 0
        and ridge_checks["private_order_id_in_receiver_native_text"] == 0
    )
    output["positions_consistent"] = (
        ridge_checks["mapped_start_ne_prefix_length"] == 0
        and ridge_checks["mapped_end_ne_input_minus_holdback"] == 0
        and ridge_checks["per_layer_count_mismatch"] == 0
        and cross_group_position_mismatches == 0
    )
    output["condition_pairing_valid"] = all(
        value == 0 for value in condition_checks.values()
    )
    output["memory_below_30gib"] = all(
        (metrics.get("max_peak_gpu_gib") or 0) < 30
        for metrics in output["checks"].values()
        if isinstance(metrics, dict) and "max_peak_gpu_gib" in metrics
    )
    output["pass"] = all([
        output["all_groups_complete"],
        output["no_leakage"],
        output["positions_consistent"],
        output["condition_pairing_valid"],
        output["memory_below_30gib"],
    ])

    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    target = args.metrics_dir / "input_audit_summary.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["pass"]:
        raise SystemExit("Stage 4 input audit failed")


if __name__ == "__main__":
    main()
