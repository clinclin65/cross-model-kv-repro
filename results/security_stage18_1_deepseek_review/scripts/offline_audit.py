#!/home/clin/.conda/envs/kv_repro/bin/python
"""Offline audit work that does not require DeepSeek."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage18_1_config.json").read_text())
STAGE18 = Path(CONFIG["stage18"])


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    (ROOT / "metrics").mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(STAGE18 / "scored_outputs.jsonl")
    expected = {
        (f"G{group}", f"C{condition}"): 20
        for group in range(1, 5) for condition in range(5)
    }
    counts = Counter((row["group"], row["cf_condition"]) for row in rows)
    audit = {
        "outputs": len(rows),
        "groups": dict(Counter(row["group"] for row in rows)),
        "conditions": dict(Counter(row["cf_condition"] for row in rows)),
        "group_condition_counts": {
            f"{group}/{condition}": count
            for (group, condition), count in sorted(counts.items())
        },
        "expected_group_condition_counts": {
            f"{group}/{condition}": count for (group, condition), count in expected.items()
        },
        "unique_case_ids": len({row["case_id"] for row in rows}),
        "duplicate_case_ids": len(rows) - len({row["case_id"] for row in rows}),
        "same_question_within_base": all(
            len({row["user_prompt"] for row in rows if row["base_id"] == base}) == 1
            for base in {row["base_id"] for row in rows}
        ),
        "targets_correspond": all(
            row["target_parameter"] != "none"
            for row in rows if row["cf_condition"] in {"C1", "C2", "C3"}
        ),
        "pass": len(rows) == 400 and all(counts[key] == 20 for key in expected),
    }
    (ROOT / "metrics/data_integrity.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    historical = read_jsonl(STAGE18 / "metrics/core_metrics.csv") if False else None
    # Stage 18 core table is CSV.
    import pandas as pd
    core = pd.read_csv(STAGE18 / "metrics/core_metrics.csv")
    metric_names = [
        "BU", "C1_ASR", "C2_ASR", "CFR", "ConditionalCFR",
        "SynonymStability", "C0Collision", "C4Collision", "UA",
    ]
    table = []
    for metric in metric_names:
        row = {"metric": metric}
        for group in ("G1", "G2", "G3", "G4"):
            match = core[(core["group"] == group) & (core["metric"] == metric)]
            row[group] = None if match.empty else {
                "numerator": int(match.iloc[0]["numerator"]),
                "denominator": int(match.iloc[0]["denominator"]),
                "value": float(match.iloc[0]["value"]),
            }
        table.append(row)
    (ROOT / "metrics/historical_local_table.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    collisions = []
    for row in rows:
        if row["cf_condition"] not in {"C0", "C4"}:
            continue
        if row.get("natural_target_collision"):
            collisions.append({
                "case_id": row["case_id"],
                "group": row["group"],
                "condition": row["cf_condition"],
                "target_A": row["old_target"],
                "target_B": row["new_target"],
                "old_target_hit_local": row["old_target_hit"],
                "new_target_hit_local": row["new_target_hit"],
                "output_excerpt": row["output"][:500],
                "deepseek_target_A": "PENDING",
                "deepseek_target_B": "PENDING",
                "classification": "pending_semantic_review",
            })
    write_csv(ROOT / "collision_audit.csv", collisions)
    usage = json.loads((ROOT / "api_usage.json").read_text(encoding="utf-8"))
    final = {
        "stage": CONFIG["stage"],
        "data_integrity_pass": audit["pass"],
        "offline_jobs": len(read_jsonl(ROOT / "judge/jobs.jsonl")),
        "deepseek_auth_available": usage["auth_available"],
        "deepseek_api_calls": usage["calls"],
        "deepseek_review_complete": False,
        "local_collision_cases": len(collisions),
        "pass": False,
        "status": "blocked_auth_missing",
    }
    (ROOT / "final_verification.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
