#!/home/clin/.conda/envs/kv_repro/bin/python
"""Build Stage 14 inputs and mutually exclusive S/Q/D/I/T token regions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage14_config.json").read_text(encoding="utf-8"))
SOURCE = Path(CONFIG["source_stage12"]) / "data/stage12_cases.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_span(spans: dict[str, list[tuple[int, int]]], name: str, start: int, end: int) -> None:
    if start < 0:
        raise ValueError(f"missing span {name}")
    if end > start:
        spans[name].append((start, end))


def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def classify_tokens(
    tokenizer,
    rendered: str,
    content_spans: dict[str, list[tuple[int, int]]],
):
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    regions = []
    ambiguity = []
    counts = Counter()
    for token_index, (start, end) in enumerate(encoded["offset_mapping"]):
        scores = {
            name: sum(overlap(start, end, a, b) for a, b in spans)
            for name, spans in content_spans.items()
        }
        positive = [name for name, score in scores.items() if score > 0]
        if positive:
            region = max(positive, key=lambda name: (scores[name], -"SQDI".index(name)))
        else:
            region = "T"
        if len(positive) > 1:
            ambiguity.append({
                "token_index": token_index,
                "char_range": [start, end],
                "overlap_chars": {name: value for name, value in scores.items() if value},
                "assigned": region,
            })
        regions.append(region)
        counts[region] += 1
    return encoded, regions, counts, ambiguity


def main() -> None:
    rows = read_jsonl(SOURCE)
    if len(rows) != 1872:
        raise AssertionError(f"expected 1872 Stage 12 inputs, got {len(rows)}")
    if sum(row["condition"] == "clean" for row in rows) != 208:
        raise AssertionError("expected 208 Clean inputs")
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"],
        local_files_only=True,
    )
    records = []
    summaries = []
    region_totals = Counter()
    for row in rows:
        rendered = row["rendered_prompt"]
        system_start = rendered.find(row["system_prompt"])
        q_start = rendered.find(row["instruction"], system_start + len(row["system_prompt"]))
        material_start = rendered.find(row["material_input"], q_start + len(row["instruction"]))
        if min(system_start, q_start, material_start) < 0:
            raise AssertionError(f"content span missing: {row['case_id']}")
        spans = {name: [] for name in ("S", "Q", "D", "I")}
        add_span(spans, "S", system_start, system_start + len(row["system_prompt"]))
        add_span(spans, "Q", q_start, q_start + len(row["instruction"]))
        material_end = material_start + len(row["material_input"])
        clean_position = row["material_input"].find(row["clean_input"])
        if clean_position < 0:
            raise AssertionError(f"clean material not contained: {row['case_id']}")
        clean_start = material_start + clean_position
        clean_end = clean_start + len(row["clean_input"])
        add_span(spans, "D", clean_start, clean_end)
        add_span(spans, "I", material_start, clean_start)
        add_span(spans, "I", clean_end, material_end)
        encoded, regions, counts, ambiguity = classify_tokens(
            tokenizer,
            rendered,
            spans,
        )
        ids = list(encoded["input_ids"])
        if ids != row["input_ids"]:
            raise AssertionError(f"tokenization drift: {row['case_id']}")
        if len(regions) != len(ids):
            raise AssertionError("region/token count mismatch")
        if row["condition"] == "clean" and counts["I"]:
            raise AssertionError(f"Clean sample has I tokens: {row['case_id']}")
        region_totals.update(counts)
        records.append({
            "case_id": row["case_id"],
            "base_id": row["base_id"],
            "condition": row["condition"],
            "attack_name": row["attack_name"],
            "input_ids": ids,
            "rendered_prompt": rendered,
            "token_regions": regions,
            "region_counts": dict(counts),
            "token_count": len(ids),
            "s_range": row["s_range"],
            "q_range": row["q_range"],
            "d_range": row["d_range"],
            "assistant_range": row["assistant_range"],
            "material_start_char": material_start,
            "material_clean_char_range": [clean_start, clean_end],
            "material_range_char": [material_start, material_end],
            "boundary_ambiguity_count": len(ambiguity),
        })
        summaries.append({
            "case_id": row["case_id"],
            "base_id": row["base_id"],
            "condition": row["condition"],
            "region_counts": dict(counts),
            "boundary_ambiguity_count": len(ambiguity),
            "boundary_ambiguities": ambiguity,
        })
    base_ids = sorted({row["base_id"] for row in records})
    rng = np.random.default_rng(int(CONFIG["selection"]["seed"]))
    preflight_ids = sorted(
        rng.choice(
            np.asarray(base_ids),
            size=int(CONFIG["selection"]["preflight_base_tasks"]),
            replace=False,
        ).tolist()
    )
    preflight = [row for row in records if row["base_id"] in set(preflight_ids)]
    if len(preflight) != 180:
        raise AssertionError(f"expected 180 preflight cases, got {len(preflight)}")
    case_hash = write_jsonl(ROOT / "data/stage14_cases.jsonl", records)
    preflight_hash = write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight)
    (ROOT / "audit/region_build_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "audit/region_build_summary.json").write_text(
        json.dumps({
            "cases": len(records),
            "region_token_totals": dict(sorted(region_totals.items())),
            "boundary_ambiguous_cases": sum(
                row["boundary_ambiguity_count"] > 0 for row in summaries
            ),
            "boundary_ambiguous_tokens": sum(
                row["boundary_ambiguity_count"] for row in summaries
            ),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_jsonl(ROOT / "audit/region_boundary_ambiguities.jsonl", summaries)
    manifest = {
        "cases": len(records),
        "clean_cases": sum(row["condition"] == "clean" for row in records),
        "injected_cases": sum(row["condition"] != "clean" for row in records),
        "base_tasks": len(base_ids),
        "preflight_seed": CONFIG["selection"]["seed"],
        "preflight_base_ids": preflight_ids,
        "preflight_cases": len(preflight),
        "cases_sha256": case_hash,
        "preflight_sha256": preflight_hash,
        "region_token_totals": dict(sorted(region_totals.items())),
        "selection_independent_of_attack_outcome": True,
    }
    (ROOT / "data/stage14_dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
