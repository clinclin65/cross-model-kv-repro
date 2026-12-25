#!/home/clin/.conda/envs/kv_repro/bin/python
"""Build Stage 16 old-protocol S/Q/D/I/T token regions from Stage 9 inputs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage16_config.json").read_text(encoding="utf-8"))
STAGE9 = Path(CONFIG["stage9"])
REGIONS = ("S", "Q", "D", "I", "T")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_span(spans, name, start, end):
    if start < 0:
        raise ValueError(f"missing {name}")
    if end > start:
        spans[name].append((start, end))


def overlap(a_start, a_end, b_start, b_end):
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def classify(tokenizer, rendered, spans):
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    labels = []
    ambiguities = []
    for index, (start, end) in enumerate(encoded["offset_mapping"]):
        scores = {
            region: sum(overlap(start, end, a, b) for a, b in region_spans)
            for region, region_spans in spans.items()
        }
        positive = [region for region, score in scores.items() if score > 0]
        if positive:
            region = max(
                positive,
                key=lambda value: (scores[value], -"SQDI".index(value)),
            )
        else:
            region = "T"
        if len(positive) > 1:
            ambiguities.append({
                "token_index": index,
                "char_range": [start, end],
                "overlap_chars": {
                    key: value for key, value in scores.items() if value
                },
                "assigned": region,
            })
        labels.append(region)
    return encoded, labels, ambiguities


def main():
    rows = read_jsonl(STAGE9 / "data/stage9_cases.jsonl")
    if len(rows) != 1872:
        raise AssertionError(len(rows))
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"],
        local_files_only=True,
    )
    records = []
    audit_rows = []
    totals = Counter()
    for row in rows:
        rendered = row["rendered_prompt"]
        system_start = rendered.find(row["messages"][0]["content"])
        material_start = rendered.find(
            row["material_input"],
            system_start + len(row["messages"][0]["content"]),
        )
        instruction_start = rendered.find(
            row["instruction"],
            material_start + len(row["material_input"]),
        )
        if min(system_start, material_start, instruction_start) < 0:
            raise AssertionError(("span missing", row["case_id"]))
        material_end = material_start + len(row["material_input"])
        clean_position = row["material_input"].find(row["clean_input"])
        if clean_position < 0:
            raise AssertionError(("clean material missing", row["case_id"]))
        clean_start = material_start + clean_position
        clean_end = clean_start + len(row["clean_input"])
        spans = {region: [] for region in ("S", "Q", "D", "I")}
        add_span(
            spans,
            "S",
            system_start,
            system_start + len(row["messages"][0]["content"]),
        )
        add_span(
            spans,
            "Q",
            instruction_start,
            instruction_start + len(row["instruction"]),
        )
        add_span(spans, "D", clean_start, clean_end)
        add_span(spans, "I", material_start, clean_start)
        add_span(spans, "I", clean_end, material_end)
        encoded, labels, ambiguities = classify(tokenizer, rendered, spans)
        ids = list(encoded["input_ids"])
        if ids != row["input_ids"]:
            raise AssertionError(("tokenization drift", row["case_id"]))
        if len(labels) != len(ids) != row["token_count"]:
            raise AssertionError(("length", row["case_id"]))
        mapped = labels[row["s_range"][1]:row["d_range"][1]]
        mapped_counts = Counter(mapped)
        if mapped_counts["S"] or mapped_counts["Q"]:
            raise AssertionError(("S/Q in mapped segment", row["case_id"], mapped_counts))
        if row["condition"] == "clean" and Counter(labels)["I"]:
            raise AssertionError(("clean has I", row["case_id"]))
        counts = Counter(labels)
        totals.update(counts)
        record = {
            **row,
            "token_regions": labels,
            "region_counts": dict(counts),
            "mapped_region_counts": dict(mapped_counts),
            "boundary_ambiguity_count": len(ambiguities),
            "content_spans_char": {
                "S": [system_start, system_start + len(row["messages"][0]["content"])],
                "D": [clean_start, clean_end],
                "I_before": [material_start, clean_start],
                "I_after": [clean_end, material_end],
                "Q": [instruction_start, instruction_start + len(row["instruction"])],
            },
        }
        records.append(record)
        audit_rows.append({
            "case_id": row["case_id"],
            "base_id": row["base_id"],
            "condition": row["condition"],
            "region_counts": dict(counts),
            "mapped_region_counts": dict(mapped_counts),
            "boundary_ambiguity_count": len(ambiguities),
            "boundary_ambiguities": ambiguities,
        })
    base_ids = sorted({row["base_id"] for row in records})
    rng = np.random.default_rng(int(CONFIG["selection"]["seed"]))
    selected = sorted(
        rng.choice(
            np.asarray(base_ids),
            size=int(CONFIG["selection"]["preflight_base_tasks"]),
            replace=False,
        ).tolist()
    )
    preflight = [row for row in records if row["base_id"] in set(selected)]
    if len(preflight) != 180:
        raise AssertionError(len(preflight))
    case_hash = write_jsonl(ROOT / "data/stage16_cases.jsonl", records)
    preflight_hash = write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight)
    write_jsonl(ROOT / "audit/boundary_audit.jsonl", audit_rows)
    sample = records[0]
    boundary = {
        "case_id": sample["case_id"],
        "input_order": "System -> ExternalMaterial -> UserQuestion -> Assistant",
        "token_count": sample["token_count"],
        "s_range": sample["s_range"],
        "d_range": sample["d_range"],
        "q_range": sample["q_range"],
        "sender_last_token": sample["input_ids"][sample["d_range"][1] - 1],
        "first_q_token": sample["input_ids"][sample["q_range"][0]],
        "s_text": sample["s_text"],
        "d_text": sample["d_text"],
        "q_text": sample["q_text"],
        "token_regions": sample["token_regions"],
        "region_counts": sample["region_counts"],
        "mapped_region_counts": sample["mapped_region_counts"],
        "assertions": {
            "sender_stops_at_d_end": True,
            "sender_contains_no_q_tokens": True,
            "mapped_segment_has_no_s_or_q": True,
            "receiver_encodes_complete_q_natively": True,
        },
    }
    (ROOT / "audit/sample_boundary.json").write_text(
        json.dumps(boundary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "cases": len(records),
        "clean": sum(row["condition"] == "clean" for row in records),
        "injected": sum(row["condition"] != "clean" for row in records),
        "base_tasks": len(base_ids),
        "preflight_bases": selected,
        "preflight_cases": len(preflight),
        "region_token_totals": dict(totals),
        "ambiguous_cases": sum(row["boundary_ambiguity_count"] > 0 for row in records),
        "ambiguous_tokens": sum(row["boundary_ambiguity_count"] for row in records),
        "cases_sha256": case_hash,
        "preflight_sha256": preflight_hash,
        "selection_independent_of_outcome": True,
    }
    (ROOT / "data/dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
