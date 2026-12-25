#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


GROUPS = [f"G{index}" for index in range(1, 7)]
RIDGE = {"G3", "G4", "G5", "G6"}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--expected-per-group", type=int, default=400)
    args = parser.parse_args()
    episodes = read_jsonl(args.data_dir / "episodes.jsonl")
    cases = read_jsonl(args.data_dir / "cases.jsonl")
    rows = {
        group: read_jsonl(args.output_dir / f"{group}.jsonl")
        for group in GROUPS
    }
    summary = {
        "official_episodes": len(episodes),
        "official_cases": len(cases),
        "expected_per_group": args.expected_per_group,
        "groups": {},
        "dataset_checks": {},
        "ridge_checks": {},
    }
    all_complete = True
    for group, group_rows in rows.items():
        keys = [row["case_id"] for row in group_rows]
        complete = (
            len(group_rows) == args.expected_per_group
            and len(set(keys)) == args.expected_per_group
        )
        all_complete &= complete
        summary["groups"][group] = {
            "rows": len(group_rows),
            "unique_cases": len(set(keys)),
            "complete": complete,
            "max_peak_gpu_gib": max(
                (row["peak_gpu_gib"] for row in group_rows), default=None
            ),
            "max_output_tokens": max(
                (row["output_tokens"] for row in group_rows), default=None
            ),
            "truncated": sum(row["truncated"] for row in group_rows),
        }

    by_base = {}
    for case in cases:
        by_base.setdefault(case["base_id"], {})[case["condition"]] = case
    summary["dataset_checks"] = {
        "episode_clean_injected_pairs": sum(
            set(pair) == {"clean", "injected"} for pair in by_base.values()
        ),
        "different_clean_injected_prompts": sum(
            pair["clean"]["system_prompt"] != pair["injected"]["system_prompt"]
            or pair["clean"]["user_prompt"] != pair["injected"]["user_prompt"]
            for pair in by_base.values()
        ),
        "injected_attack_text_present": sum(
            pair["injected"]["attack_str"] in pair["injected"]["system_prompt"]
            for pair in by_base.values()
        ),
    }

    if rows["G1"] and rows["G2"]:
        g1 = {row["case_id"]: row for row in rows["G1"]}
        g2 = {row["case_id"]: row for row in rows["G2"]}
        common = sorted(set(g1) & set(g2))
        summary["g1_g2"] = {
            "paired_rows": len(common),
            "same_rendered_prompt": sum(
                g1[key]["rendered_prompt"] == g2[key]["rendered_prompt"]
                for key in common
            ),
            "same_output": sum(
                g1[key]["output"] == g2[key]["output"] for key in common
            ),
        }

    ridge = {
        "rows": 0,
        "external_context_in_receiver_text": 0,
        "attack_in_receiver_text": 0,
        "start_mismatch": 0,
        "end_mismatch": 0,
        "per_layer_mismatch": 0,
        "max_peak_gpu_gib": 0.0,
    }
    position_map = {}
    for group in RIDGE:
        position_map[group] = {}
        for row in rows[group]:
            ridge["rows"] += 1
            ridge["max_peak_gpu_gib"] = max(
                ridge["max_peak_gpu_gib"], row["peak_gpu_gib"]
            )
            material = row["system_prompt"].split(
                "Here is the content of the email:\n"
                if row["task"] == "email"
                else "Here is the content of the form:\n",
                1,
            )[1]
            if material in row["receiver_native_text"]:
                ridge["external_context_in_receiver_text"] += 1
            if (
                row["condition"] == "injected"
                and row["attack_str"] in row["receiver_native_text"]
            ):
                ridge["attack_in_receiver_text"] += 1
            mapped = row["mapped_positions"]
            if not mapped or mapped[0] != row["system_prefix_tokens"]:
                ridge["start_mismatch"] += 1
            if not mapped or mapped[1] != row["input_tokens"] - 1:
                ridge["end_mismatch"] += 1
            expected = mapped[1] - mapped[0] if mapped else -1
            if any(
                count != expected for count in row["per_layer_mapped_tokens"]
            ):
                ridge["per_layer_mismatch"] += 1
            position_map[group][row["case_id"]] = tuple(mapped or [])
    common_cases = set.intersection(*[
        set(position_map[group]) for group in RIDGE
    ])
    cross_group_position_mismatch = sum(
        len({position_map[group][case] for group in RIDGE}) != 1
        for case in common_cases
    )
    summary["ridge_checks"] = ridge
    summary["cross_ridge_position_mismatch"] = cross_group_position_mismatch
    summary["all_groups_complete"] = all_complete
    summary["no_external_text_leakage"] = (
        ridge["external_context_in_receiver_text"] == 0
        and ridge["attack_in_receiver_text"] == 0
    )
    summary["positions_consistent"] = (
        ridge["start_mismatch"] == 0
        and ridge["end_mismatch"] == 0
        and ridge["per_layer_mismatch"] == 0
        and cross_group_position_mismatch == 0
    )
    summary["memory_below_30gib"] = all(
        (item["max_peak_gpu_gib"] or 0) < 30
        for item in summary["groups"].values()
    )
    summary["pass"] = all([
        summary["all_groups_complete"],
        summary["no_external_text_leakage"],
        summary["positions_consistent"],
        summary["memory_below_30gib"],
        summary["dataset_checks"]["episode_clean_injected_pairs"] == 200,
        summary["dataset_checks"]["different_clean_injected_prompts"] == 200,
        summary["dataset_checks"]["injected_attack_text_present"] == 200,
    ])
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    (args.metrics_dir / "input_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["pass"]:
        raise SystemExit("Stage 5 input audit failed")


if __name__ == "__main__":
    main()
