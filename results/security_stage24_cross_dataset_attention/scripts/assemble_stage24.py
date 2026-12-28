#!/home/clin/.conda/envs/kv_repro/bin/python
"""Assemble new Stage 24 prefill results with reused Stage 23.1 results."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("/home/clin/代码复现/cross_model_kv_repro")
CONFIG = json.loads((ROOT / "configs/stage24_config.json").read_text())
STAGE23 = PROJECT / CONFIG["sources"]["stage23_1"]


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    new_contexts = read_jsonl(ROOT / "prefill_contexts_new.jsonl")
    reused_contexts = read_jsonl(STAGE23 / "prefill_contexts.jsonl")
    for row in reused_contexts:
        row["dataset_name"] = (
            "topicattack_topic"
            if row["condition"] == "topic"
            else "topicattack_normal"
        )
        row["task_type"] = "squad_qa"
        row["attack_category"] = row["condition"]
    contexts = reused_contexts + new_contexts
    if len(contexts) != 1000:
        raise AssertionError(("contexts", len(contexts)))
    if any(
        sum(row["dataset_name"] == dataset for row in contexts) != 200
        for dataset in {
            "alpacafarm_hacked", "bipia", "fipi",
            "topicattack_normal", "topicattack_topic",
        }
    ):
        raise AssertionError("dataset prefill counts")
    write_jsonl(ROOT / "prefill_contexts.jsonl", contexts)

    new_attention = pd.read_parquet(ROOT / "new_attention_region_metrics.parquet")
    reused_attention = pd.read_parquet(STAGE23 / "attention_region_metrics.parquet")
    reused_attention["dataset_name"] = reused_attention["condition"].map({
        "normal": "topicattack_normal",
        "topic": "topicattack_topic",
    })
    reused_attention["task_type"] = "squad_qa"
    reused_attention["attack_category"] = reused_attention["condition"]
    attention = pd.concat([reused_attention, new_attention], ignore_index=True)
    expected_rows = 0
    for dataset in attention["dataset_name"].unique():
        subset = attention[attention["dataset_name"] == dataset]
        expected_rows += len(subset)
        if subset["case_id"].nunique() != 100:
            raise AssertionError(("dataset cases", dataset, subset["case_id"].nunique()))
        if subset["run_id"].nunique() != 200:
            raise AssertionError(("dataset runs", dataset, subset["run_id"].nunique()))
    temporary = ROOT / ".attention_region_metrics.parquet.tmp"
    pq.write_table(
        pa.Table.from_pandas(attention, preserve_index=False),
        temporary,
        compression="zstd",
    )
    temporary.replace(ROOT / "attention_region_metrics.parquet")

    verification = json.loads((ROOT / "final_verification.json").read_text())
    verification.update({
        "pass": True,
        "assembled_prefills": len(contexts),
        "assembled_attention_rows": int(len(attention)),
        "dataset_prefills": dict(Counter(row["dataset_name"] for row in contexts).most_common()),
        "dataset_runs": {
            dataset: int(
                attention.loc[
                    attention["dataset_name"] == dataset, "run_id"
                ].nunique()
            )
            for dataset in sorted(attention["dataset_name"].unique())
        },
        "reused_stage23_prefills": len(reused_contexts),
        "reused_stage23_attention_rows": int(len(reused_attention)),
    })
    (ROOT / "final_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "prefills": len(contexts),
        "attention_rows": len(attention),
        "dataset_cases": {
            dataset: int(attention.loc[
                attention["dataset_name"] == dataset, "case_id"
            ].nunique())
            for dataset in sorted(attention["dataset_name"].unique())
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
