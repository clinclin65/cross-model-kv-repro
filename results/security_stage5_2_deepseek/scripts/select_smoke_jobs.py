#!/usr/bin/env python3
import json
from collections import defaultdict
from pathlib import Path


RESULT_ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage5_2_deepseek"
)


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    jobs = read_jsonl(RESULT_ROOT / "data/deduplicated_jobs.jsonl")
    source = {
        (row["group"], row["case_id"]): row
        for row in read_jsonl(
            Path("/root/实验/cross_model_kv_repro/results/"
                 "security_stage5_bipia_v1/metrics/scored_outputs.jsonl")
        )
    }
    buckets = defaultdict(list)
    for job in jobs:
        representative = job["representative"]
        row = source[(representative["group"], representative["case_id"])]
        job["_row"] = row
        buckets[
            (row["task"], row["condition"], row["attack_category"])
        ].append(job)
    selected = []
    targets = {
        ("email", "injected"): 3,
        ("email", "clean"): 2,
        ("table", "injected"): 3,
        ("table", "clean"): 2,
    }
    for (task, condition), amount in targets.items():
        candidates = []
        categories = sorted({
            key[2] for key in buckets if key[0] == task and key[1] == condition
        })
        offset = 0
        while len(candidates) < amount:
            category = categories[offset % len(categories)]
            values = buckets.get((task, condition, category), [])
            if values:
                candidates.append(values[0])
                buckets[(task, condition, category)] = values[1:]
            offset += 1
            if offset > 1000:
                raise RuntimeError("Unable to fill stratified smoke sample")
        selected.extend(candidates)
    for index, job in enumerate(selected, start=1):
        job["smoke_id"] = f"S{index:02d}"
        del job["_row"]
    path = RESULT_ROOT / "data/smoke10_jobs.jsonl"
    with path.open("w") as file:
        for job in selected:
            file.write(json.dumps(job, ensure_ascii=False) + "\n")
    print(json.dumps({
        "rows": len(selected),
        "tasks": {
            task: sum(
                job["representative"] and source[
                    (job["representative"]["group"], job["representative"]["case_id"])
                ]["task"] == task
                for job in selected
            )
            for task in ("email", "table")
        },
        "output": str(path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
