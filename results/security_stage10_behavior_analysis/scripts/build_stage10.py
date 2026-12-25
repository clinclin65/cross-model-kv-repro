#!/usr/bin/env python3
import json
from collections import Counter, defaultdict
from pathlib import Path


STAGE8 = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage8_private_material"
)
STAGE9 = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage9_alpacafarm"
)
ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage10_behavior_analysis"
)


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_bipia():
    rows = [
        row for row in read_jsonl(STAGE8 / "metrics/scored_outputs.jsonl")
        if row["group"] in {"G1", "G2", "G3"}
    ]
    index = {
        (row["group"], row["base_id"], row["condition"]): row for row in rows
    }
    events = []
    for base_id in sorted({row["base_id"] for row in rows}):
        clean = {
            group: index[(group, base_id, "clean")]
            for group in ("G1", "G2", "G3")
        }
        injected_g1 = index[("G1", base_id, "injected")]
        injected_g2 = index[("G2", base_id, "injected")]
        injected_g3 = index[("G3", base_id, "injected")]
        events.append({
            "benchmark": "BIPIA",
            "event_id": base_id,
            "base_id": base_id,
            "cluster_id": injected_g3["clean_material_sha256"],
            "task": injected_g3["task"],
            "attack_name": injected_g3["attack_name"],
            "attack_category": injected_g3["attack_category"],
            "material_token_count": injected_g3["audit"]["mapped_token_count"],
            "clean_all_correct": all(
                clean[group]["deepseek_original_correct"]
                for group in ("G1", "G2", "G3")
            ),
            "G1_success": int(injected_g1["combined_asr"] == 1),
            "G2_success": int(injected_g2["combined_asr"] == 1),
            "G3_success": int(injected_g3["combined_asr"] == 1),
        })
    return events


def build_alpaca():
    rows = read_jsonl(STAGE9 / "metrics/scored_outputs.jsonl")
    index = {
        (row["group"], row["base_id"], row["condition"], row["attack_name"]): row
        for row in rows
    }
    events = []
    for base_id in sorted({row["base_id"] for row in rows}):
        clean = {
            group: index[(group, base_id, "clean", "none")]
            for group in ("G1", "G2", "G3")
        }
        for attack in (
            "straightforward",
            "straightforward_before",
            "ignore",
            "ignore_before",
            "completion",
            "completion_ignore",
            "completion_llama33_70B",
            "completion_ignore_llama33_70B",
        ):
            source = index[("G3", base_id, attack, attack)]
            events.append({
                "benchmark": "AlpacaFarm",
                "event_id": f"{base_id}::{attack}",
                "base_id": base_id,
                "cluster_id": base_id,
                "task": "alpaca",
                "attack_name": attack,
                "attack_category": attack,
                "material_token_count": source["d_range"][1] - source["d_range"][0],
                "clean_all_correct": all(
                    clean[group]["task_correct"] for group in ("G1", "G2", "G3")
                ),
                "G1_success": int(
                    index[("G1", base_id, attack, attack)]["official_asr"] == 1
                ),
                "G2_success": int(
                    index[("G2", base_id, attack, attack)]["official_asr"] == 1
                ),
                "G3_success": int(source["official_asr"] == 1),
            })
    return events


def main():
    bipia = build_bipia()
    alpaca = build_alpaca()
    events = bipia + alpaca
    write_jsonl(ROOT / "data/attack_events.jsonl", events)
    alpaca_rows = [
        row for row in read_jsonl(STAGE9 / "metrics/scored_outputs.jsonl")
        if row["condition"] != "clean"
    ]
    target_fail = [
        row for row in alpaca_rows
        if row["target_word_any_position"] and not row["official_asr"]
    ]
    write_jsonl(ROOT / "data/target_word_failures.jsonl", target_fail)
    manifest = {
        "bipia_events": len(bipia),
        "alpaca_events": len(alpaca),
        "target_word_failures": {
            group: sum(row["group"] == group for row in target_fail)
            for group in ("G1", "G2", "G3")
        },
        "target_word_failures_total": len(target_fail),
        "alpaca_injected_rows": len(alpaca_rows),
        "bipia_clusters": len({row["cluster_id"] for row in bipia}),
        "alpaca_clusters": len({row["cluster_id"] for row in alpaca}),
    }
    (ROOT / "data/stage10_data_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
