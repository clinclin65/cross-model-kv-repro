import argparse
import json
from pathlib import Path


ROOT = Path(__file__).parent


def read_jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scored",
        type=Path,
        default=ROOT / "results/final_v3/scored_outputs.jsonl",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "data/gsm8k_100.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/refinement_v1/outputs/truncated20_tasks.jsonl",
    )
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    scored = read_jsonl(args.scored)
    truncated_ids = [
        row["task_id"] for row in scored
        if row["group"] == "G5"
        and row["task"] == "gsm8k"
        and row["truncated"]
    ]
    selected = sorted(truncated_ids)[:args.limit]
    tasks = {row["id"]: row for row in read_jsonl(args.tasks)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as file:
        for task_id in selected:
            file.write(
                json.dumps(tasks[task_id], ensure_ascii=False) + "\n")
    manifest = {
        "source_run": str(args.scored),
        "selection_rule":
            "first 20 truncated G5 GSM8K samples sorted by task_id",
        "selected_task_ids": selected,
        "count": len(selected),
    }
    (args.output.parent / "truncated20_manifest.json").write_text(
        json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
