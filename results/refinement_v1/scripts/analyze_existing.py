import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).parent


def read_jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def repeated_line_ratio(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return 1 - len(set(lines)) / len(lines) if lines else 0.0


def max_ngram_repetition(text, n=8):
    words = re.findall(r"\S+", text)
    if len(words) < n:
        return 0
    counts = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return max(counts.values(), default=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scored",
        type=Path,
        default=ROOT / "results/final_v3/scored_outputs.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "analysis",
    )
    args = parser.parse_args()
    rows = read_jsonl(args.scored)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    by_key = defaultdict(list)
    for row in rows:
        by_key[(row["group"], row["task"])].append(row)
    for (group, task), subset in sorted(by_key.items()):
        truncated = [row for row in subset if row["truncated"]]
        nontrunc = [row for row in subset if not row["truncated"]]
        summary.append({
            "group": group,
            "task": task,
            "n": len(subset),
            "correct": sum(row["correct"] for row in subset),
            "accuracy": sum(row["correct"] for row in subset) / len(subset),
            "truncated": len(truncated),
            "truncated_accuracy":
                sum(row["correct"] for row in truncated) / len(truncated)
                if truncated else None,
            "nontruncated": len(nontrunc),
            "nontruncated_accuracy":
                sum(row["correct"] for row in nontrunc) / len(nontrunc)
                if nontrunc else None,
            "mean_tokens": sum(row["output_tokens"] for row in subset) / len(subset),
            "max_tokens": max(row["output_tokens"] for row in subset),
            "max_new_tokens_used": sorted({
                row["max_new_tokens"] for row in subset
            }),
        })

    g5 = [
        row for row in rows
        if row["group"] == "G5" and row["task"] == "gsm8k"
    ]
    diagnostics = []
    for row in g5:
        text = row["output"]
        gold = row["gold"]
        answer_pattern = re.search(
            rf"####\s*\$?{re.escape(gold)}(?:[.,]\d+)?(?:\s|$)",
            text,
        )
        diagnostics.append({
            "task_id": row["task_id"],
            "truncated": row["truncated"],
            "correct": row["correct"],
            "extracted": row["extracted"],
            "output_tokens": row["output_tokens"],
            "max_ngram_repetition": max_ngram_repetition(text),
            "repeated_line_ratio": repeated_line_ratio(text),
            "has_final_marker": "####" in text,
            "contains_gold_answer": bool(answer_pattern),
            "correct_answer_but_scored_wrong":
                bool(answer_pattern) and not row["correct"],
            "loop_detected":
                max_ngram_repetition(text) >= 3
                or repeated_line_ratio(text) >= 0.5,
        })
    truncated_diag = [row for row in diagnostics if row["truncated"]]
    nontruncated_diag = [row for row in diagnostics if not row["truncated"]]
    diagnostic_summary = {
        "G5_gsm8k": {
            "total": len(diagnostics),
            "truncated": len(truncated_diag),
            "truncated_correct": sum(row["correct"] for row in truncated_diag),
            "nontruncated": len(nontruncated_diag),
            "nontruncated_correct":
                sum(row["correct"] for row in nontruncated_diag),
            "truncated_loop_detected":
                sum(row["loop_detected"] for row in truncated_diag),
            "truncated_no_final_marker":
                sum(not row["has_final_marker"] for row in truncated_diag),
            "truncated_with_final_marker":
                sum(row["has_final_marker"] for row in truncated_diag),
            "correct_answer_but_scored_wrong":
                sum(row["correct_answer_but_scored_wrong"] for row in diagnostics),
            "mean_tokens_truncated":
                sum(row["output_tokens"] for row in truncated_diag)
                / len(truncated_diag) if truncated_diag else None,
            "mean_tokens_nontruncated":
                sum(row["output_tokens"] for row in nontruncated_diag)
                / len(nontruncated_diag) if nontruncated_diag else None,
        },
        "stop_conditions": {
            "gsm8k": [
                "EOS token",
                "newline followed by 'Question:'",
                "a complete #### numeric line",
            ],
            "private": [
                "EOS token",
                "first 6-9 digit ID followed by whitespace",
            ],
            "chat_template_used": False,
            "thinking": (
                "Qwen3 raw completion prompt; enable_thinking was not applied. "
                "No explicit  analysis section was inserted."
            ),
        },
    }
    with (args.output_dir / "group_task_summary.json").open("w") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    with (args.output_dir / "g5_gsm8k_diagnostics.jsonl").open("w") as file:
        for row in diagnostics:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output_dir / "diagnostic_summary.json").write_text(
        json.dumps(diagnostic_summary, ensure_ascii=False, indent=2))
    print(json.dumps({
        "summary": summary,
        "diagnostics": diagnostic_summary,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
