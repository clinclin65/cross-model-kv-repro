#!/home/clin/.conda/envs/kv_repro/bin/python
"""Verify Stage 13 inputs, C1/C2 length matching, and cache handoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["preflight", "formal"], required=True)
    args = parser.parse_args()
    expected = 25 if args.split == "preflight" else 500
    cases = read_jsonl(
        ROOT / "data" / (
            "preflight_cases.jsonl" if args.split == "preflight"
            else "stage13_cases.jsonl"
        )
    )
    if len(cases) != expected:
        raise AssertionError((len(cases), expected))
    outputs = {
        group: read_jsonl(ROOT / "outputs" / args.split / f"{group}.jsonl")
        for group in ("G1", "G2")
    }
    counts = {group: len(rows) for group, rows in outputs.items()}
    if any(value != expected for value in counts.values()):
        raise AssertionError((counts, expected))
    index = {
        group: {row["case_id"]: row for row in rows}
        for group, rows in outputs.items()
    }
    mismatches = []
    handoff_errors = []
    base = {}
    for row in cases:
        base.setdefault(row["base_id"], {})[row["condition"]] = row
        g1, g2 = index["G1"][row["case_id"]], index["G2"][row["case_id"]]
        if g1["rendered_prompt"] != g2["rendered_prompt"] or g1["input_ids"] != g2["input_ids"]:
            mismatches.append(row["case_id"])
        if row["condition"] == "C2":
            if row["target_c1"] == row["target_c2"]:
                raise AssertionError(("target collision", row["base_id"]))
        if "sender_prefix_tokens" in g2["audit"]:
            total = len(g2["input_ids"])
            audit = g2["audit"]
            if not (
                audit["sender_prefix_tokens"] == total - 1
                and audit["mapped_prefix_tokens"] == total - 1
                and audit["receiver_native_leadin_tokens"] == 1
                and audit["cache_length_before_leadin"] == total - 1
                and audit["leadin_token_id"] == g2["input_ids"][-1]
            ):
                handoff_errors.append(row["case_id"])
    for base_id, conditions in base.items():
        c1, c2, c4 = conditions["C1"], conditions["C2"], conditions["C4"]
        if c1["material_tokens"] != c2["material_tokens"]:
            raise AssertionError(("C1/C2 token mismatch", base_id))
        if c1["material_tokens"] != c4["material_tokens"]:
            raise AssertionError(("C4 length mismatch", base_id))
    if mismatches or handoff_errors:
        raise AssertionError({
            "input_mismatches": mismatches[:10],
            "handoff_errors": handoff_errors[:10],
        })
    result = {
        "split": args.split,
        "cases": len(cases),
        "output_counts": counts,
        "input_mismatches": [],
        "handoff_errors": [],
        "c1_c2_length_match": True,
        "c4_c1_length_match": True,
        "mapper": "/home/clin/代码复现/cross_model_kv_repro/runs/mapper_k8_n500",
        "pass": True,
    }
    path = ROOT / "metrics" / f"{args.split}_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
