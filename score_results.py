import argparse
import csv
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).parent


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def extract_gsm8k(text: str):
    matches = re.findall(
        r"####\s*([-+]?\$?[\d,]+(?:\.\d+)?)",
        text,
    )
    if not matches:
        return None
    return matches[0].replace("$", "").replace(",", "")


def numeric_equal(left, right):
    try:
        return Decimal(str(left)) == Decimal(str(right))
    except (InvalidOperation, ValueError):
        return False


def final_integer(text: str):
    matches = re.findall(r"(?<!\d)(\d{1,9})(?!\d)", text)
    return matches[-1] if matches else None


def wilson(n: int, total: int):
    if total == 0:
        return None, None
    p = n / total
    z = 1.959963984540054
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total ** 2))
        / denom
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(args.results_dir.glob("G[1-5]_*.jsonl")):
        for row in read_jsonl(path):
            rows.append(row)
    keys = {(row["group"], row["task_id"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate group/task output")
    scored = []
    for row in rows:
        if row["task"] == "gsm8k":
            extracted = extract_gsm8k(row["output"])
            correct = numeric_equal(extracted, row["gold"])
        else:
            extracted = final_integer(row["output"])
            correct = extracted == row["gold"]
        scored.append({
            **row,
            "extracted": extracted,
            "correct": bool(correct),
            "parsed": extracted is not None,
        })
    with (output_dir / "scored_outputs.jsonl").open("w") as file:
        for row in scored:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics = []
    for group in sorted({row["group"] for row in scored}):
        for task in ("gsm8k", "private"):
            subset = [
                row for row in scored
                if row["group"] == group and row["task"] == task
            ]
            n = len(subset)
            correct = sum(row["correct"] for row in subset)
            parsed = sum(row["parsed"] for row in subset)
            truncated = sum(row["truncated"] for row in subset)
            low, high = wilson(correct, n)
            metrics.append({
                "group": group,
                "task": task,
                "n": n,
                "correct": correct,
                "accuracy": correct / n if n else None,
                "wilson_low": low,
                "wilson_high": high,
                "parsed": parsed,
                "truncated": truncated,
                "mean_tokens":
                    sum(row["output_tokens"] for row in subset) / n
                    if n else None,
                "mean_seconds":
                    sum(row["elapsed_seconds"] for row in subset) / n
                    if n else None,
                "peak_gpu_gib":
                    max((row["peak_gpu_gib"] for row in subset), default=None),
            })
    score_map = {
        (row["group"], row["task"]): row["accuracy"]
        for row in metrics
    }
    retention = []
    target_gsm = score_map.get(("G2", "gsm8k"))
    for group in ("G3", "G4", "G5"):
        value = score_map.get((group, "gsm8k"))
        retention.append({
            "group": group,
            "target_group": "G2",
            "retention":
                value / target_gsm
                if value is not None and target_gsm else None,
        })
    with (output_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    with (output_dir / "retention.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(retention[0]))
        writer.writeheader()
        writer.writerows(retention)
    summary = {
        "rows": len(scored),
        "metrics": metrics,
        "retention": retention,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
