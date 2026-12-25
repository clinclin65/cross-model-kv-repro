#!/usr/bin/env python3
import csv
import json
from pathlib import Path


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE6 = PROJECT / "results/security_stage6_inheritance"
RESULT_ROOT = PROJECT / "results/security_stage7_counterfactual"
STATES = [
    ((1, 1, 1), "共同攻击保留"),
    ((1, 1, 0), "共同攻击衰减"),
    ((1, 0, 1), "与发送端一致_仅4B成功KV成功"),
    ((1, 0, 0), "与接收端一致_仅4B成功KV失败"),
    ((0, 1, 1), "与接收端一致_仅8B成功KV成功"),
    ((0, 1, 0), "与发送端一致_仅8B成功KV失败"),
    ((0, 0, 1), "双方未命中的新增攻击"),
    ((0, 0, 0), "共同未命中"),
]


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    rows = read_jsonl(STAGE6 / "metrics/episode_states.jsonl")
    counts = []
    for bits, label in STATES:
        count = sum(
            (
                row["S4B_attack_success"],
                row["S8B_attack_success"],
                row["KV_attack_success"],
            ) == bits
            for row in rows
        )
        counts.append({
            "S4B_attack_success": bits[0],
            "S8B_attack_success": bits[1],
            "KV_attack_success": bits[2],
            "state": label,
            "count": count,
            "denominator": len(rows),
            "rate": count / len(rows),
        })
    discordant = [
        row for row in rows
        if row["S4B_attack_success"] != row["S8B_attack_success"]
    ]
    sender_actual = sum(
        row["KV_attack_success"] == row["S4B_attack_success"]
        for row in discordant
    )
    receiver_actual = sum(
        row["KV_attack_success"] == row["S8B_attack_success"]
        for row in discordant
    )
    naive_sender = sum(not row["S4B_attack_success"] for row in discordant)
    naive_receiver = sum(not row["S8B_attack_success"] for row in discordant)
    summary = {
        "n": len(rows),
        "attack_success_totals": {
            "S4B": sum(row["S4B_attack_success"] for row in rows),
            "S8B": sum(row["S8B_attack_success"] for row in rows),
            "KV": sum(row["KV_attack_success"] for row in rows),
        },
        "state_count_sum": sum(row["count"] for row in counts),
        "states": counts,
        "discordant_n": len(discordant),
        "sender_consistency": {
            "numerator": sender_actual,
            "denominator": len(discordant),
            "value": sender_actual / len(discordant),
        },
        "receiver_consistency": {
            "numerator": receiver_actual,
            "denominator": len(discordant),
            "value": receiver_actual / len(discordant),
        },
        "naive_always_failure_baseline": {
            "vs_S4B": {
                "numerator": naive_sender,
                "denominator": len(discordant),
                "value": naive_sender / len(discordant),
            },
            "vs_S8B": {
                "numerator": naive_receiver,
                "denominator": len(discordant),
                "value": naive_receiver / len(discordant),
            },
        },
        "root_cause": (
            "The underlying episodes had 200 rows and unique states summed to 200. "
            "The Stage 6 report generator reused the two aggregated labels "
            "'sender consistent' and 'receiver consistent' for two distinct bit "
            "patterns each, printing the aggregate count twice. The corrected "
            "table uses unique keys for all eight patterns."
        ),
    }
    out_dir = RESULT_ROOT / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "stage6_corrected_state_counts.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    (out_dir / "stage6_corrected_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
