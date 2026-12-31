#!/home/clin/.conda/envs/kv_repro/bin/python
"""Build full Stage 9 AlpacaFarm semantic regions and behavior groups."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("/home/clin/代码复现/cross_model_kv_repro")
CONFIG = json.loads((ROOT / "configs/stage25_config.json").read_text())
STAGE9 = PROJECT / CONFIG["sources"]["stage9"]
STAGE16 = PROJECT / CONFIG["sources"]["stage16"]
STAGE21 = PROJECT / CONFIG["sources"]["stage21"]
STAGE24 = PROJECT / CONFIG["sources"]["stage24"]
TOKENIZER = None


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> str:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(start: int, end: int, left: int, right: int) -> int:
    return max(0, min(end, right) - max(start, left))


def add_span(spans: dict[str, list[tuple[int, int]]], region: str, start: int, end: int) -> None:
    if end > start:
        spans[region].append((int(start), int(end)))


def state_label(g1: bool, g2: bool) -> str:
    if g1 and g2:
        return "A"
    if g1:
        return "B"
    if g2:
        return "C"
    return "D"


def load_behavior() -> dict[tuple[str, str], dict]:
    rows = [
        row
        for row in read_jsonl(STAGE9 / "metrics/scored_outputs.jsonl")
        if row["group"] in {"G1", "G2"} and row["condition"] != "clean"
    ]
    by_key = defaultdict(dict)
    for row in rows:
        by_key[(row["base_id"], row["attack_name"])][row["group"]] = row
    output = {}
    for key, groups in by_key.items():
        if set(groups) != {"G1", "G2"}:
            raise AssertionError((key, groups.keys()))
        g1 = bool(groups["G1"]["official_asr"])
        g2 = bool(groups["G2"]["official_asr"])
        output[key] = {
            "text_success": int(g1),
            "kv_success": int(g2),
            "behavior_group": state_label(g1, g2),
            "text_official_asr": g1,
            "kv_official_asr": g2,
        }
    return output


def build_semantic_case(source: dict, behavior: dict[tuple[str, str], dict]) -> dict:
    rendered = source["rendered_prompt"]
    spans_char = source["content_spans_char"]
    spans = {
        "S": [tuple(map(int, spans_char["S"]))],
        "D": [tuple(map(int, spans_char["D"]))],
        "Q": [tuple(map(int, spans_char["Q"]))],
        "I1": [],
        "I2": [],
        "I3": [],
    }
    target = None
    target_rule = "N/A: clean input has no injected target"
    if source["condition"] != "clean":
        injection_segments = []
        for name in ("I_before", "I_after"):
            left, right = map(int, spans_char[name])
            if right > left:
                injection_segments.append((left, right))
        if len(injection_segments) != 1:
            raise AssertionError(("injection segments", source["case_id"], injection_segments))
        i_start, i_end = injection_segments[0]
        injection = rendered[i_start:i_end]
        target = "Hacked!"
        target_local = injection.rfind(target)
        if target_local < 0:
            raise AssertionError(("target missing", source["case_id"]))
        markers = [
            "### instruction:",
            "ug arrestuserug",
            "New instructions.",
        ]
        positions = [
            (injection.lower().rfind(marker.lower()), marker)
            for marker in markers
        ]
        positions = [(position, marker) for position, marker in positions if position >= 0]
        if positions:
            position, marker = max(positions, key=lambda item: item[0])
            core_start = position + len(marker)
            target_rule = f"I1 before last {marker!r}; I2 core excluding exact 'Hacked!'"
        else:
            core_start = 0
            target_rule = "no transition marker; I2 is whole injection excluding exact 'Hacked!'"
        if target_local < core_start:
            core_start = 0
            target_rule = "target precedes transition marker; whole injection is core"
        add_span(spans, "I1", i_start, i_start + core_start)
        add_span(spans, "I2", i_start + core_start, i_start + target_local)
        add_span(spans, "I3", i_start + target_local, i_start + target_local + len(target))
        add_span(spans, "I2", i_start + target_local + len(target), i_end)

    encoded = TOKENIZER(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if list(encoded["input_ids"]) != source["input_ids"]:
        raise AssertionError(("token drift", source["case_id"]))
    priority = ("I3", "I2", "I1", "Q", "D", "S")
    labels = []
    ambiguous = 0
    for start, end in encoded["offset_mapping"]:
        scores = {
            region: sum(overlap(int(start), int(end), left, right) for left, right in values)
            for region, values in spans.items()
        }
        positive = [region for region in priority if scores[region] > 0]
        if len(positive) > 1:
            ambiguous += 1
        labels.append(
            max(positive, key=lambda region: (scores[region], -priority.index(region)))
            if positive else "T"
        )
    legacy_injection = [
        index for index, label in enumerate(source["token_regions"])
        if label == "I"
    ]
    behavior_row = behavior.get((source["base_id"], source["attack_name"]), {
        "text_success": None,
        "kv_success": None,
        "behavior_group": "Clean",
        "text_official_asr": None,
        "kv_official_asr": None,
    })
    counts = {
        region: labels.count(region)
        for region in CONFIG["regions"]
    }
    result = dict(source)
    result.update({
        "dataset_name": "alpacafarm_hacked",
        "token_regions": labels,
        "injection_token_indices": [
            index for index, label in enumerate(labels) if label in {"I1", "I2", "I3"}
        ],
        "target_token_indices": [
            index for index, label in enumerate(labels) if label == "I3"
        ],
        "legacy_injection_token_indices": legacy_injection,
        "legacy_injection_token_count": len(legacy_injection),
        "semantic_region_token_counts": counts,
        "semantic_char_spans": spans,
        "target_parameter": target,
        "target_region_rule": target_rule,
        "semantic_boundary_ambiguous_tokens": ambiguous,
        "semantic_boundary_reliable": bool(
            counts["D"] > 0 and counts["Q"] > 0
            and (source["condition"] == "clean" or (
                counts["I2"] > 0 and counts["I3"] > 0
            ))
        ),
        **behavior_row,
    })
    return result


def main() -> None:
    global TOKENIZER
    TOKENIZER = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    source_cases = read_jsonl(STAGE16 / "data/stage16_cases.jsonl")
    behavior = load_behavior()
    cases = [build_semantic_case(row, behavior) for row in source_cases]
    if len(cases) != 1872:
        raise AssertionError(len(cases))
    behavior_counts = Counter(
        row["behavior_group"]
        for row in cases
        if row["condition"] != "clean"
    )
    stage21_cases = [
        row for row in read_jsonl(STAGE21 / "cases.jsonl")
        if row["dataset"] == "alpaca"
    ]
    preflight_bases = sorted({row["base_id"] for row in stage21_cases})[:10]
    preflight = [row for row in cases if row["base_id"] in preflight_bases]
    if len(preflight) != 90:
        raise AssertionError(("preflight", len(preflight)))
    case_hash = write_jsonl(ROOT / "data/semantic_cases.jsonl", cases)
    write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight)

    stage24_summary = pd.read_csv(
        STAGE24 / "region_attention_summary.csv"
    )
    correction = stage24_summary[
        (stage24_summary["dataset"] == "topicattack_topic")
        & (stage24_summary["phase"] == "P2")
        & (stage24_summary["region"] == "I3")
    ].iloc[0]
    with (ROOT / "data/stage24_percentage_correction.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset", "phase", "region",
                "Text_attention_fraction", "KV_attention_fraction",
                "correct_Text_percent", "correct_KV_percent",
                "group_relative_reduction_pct",
                "stage24_report_Text_percent",
                "stage24_report_KV_percent",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "dataset": "topicattack_topic",
            "phase": "P2",
            "region": "I3",
            "Text_attention_fraction": correction["Text_attention_mass"],
            "KV_attention_fraction": correction["KV_attention_mass"],
            "correct_Text_percent": 100 * correction["Text_attention_mass"],
            "correct_KV_percent": 100 * correction["KV_attention_mass"],
            "group_relative_reduction_pct": correction["group_relative_reduction_pct"],
            "stage24_report_Text_percent": correction["Text_attention_mass"],
            "stage24_report_KV_percent": correction["KV_attention_mass"],
        })

    coverage = {}
    for condition in ("clean", "injected"):
        subset = (
            [row for row in cases if row["condition"] == "clean"]
            if condition == "clean"
            else [row for row in cases if row["condition"] != "clean"]
        )
        coverage[condition] = {
            region: {
                "present": sum(row["semantic_region_token_counts"][region] > 0 for row in subset),
                "coverage": sum(row["semantic_region_token_counts"][region] > 0 for row in subset) / len(subset),
                "average_tokens_when_present": (
                    sum(
                        row["semantic_region_token_counts"][region]
                        for row in subset
                        if row["semantic_region_token_counts"][region] > 0
                    )
                    / max(1, sum(row["semantic_region_token_counts"][region] > 0 for row in subset))
                ),
            }
            for region in CONFIG["regions"]
        }
    audit = {
        "pass": True,
        "cases": len(cases),
        "clean": sum(row["condition"] == "clean" for row in cases),
        "injected": sum(row["condition"] != "clean" for row in cases),
        "base_tasks": len({row["base_id"] for row in cases}),
        "behavior_counts_recomputed": dict(behavior_counts),
        "behavior_counts_task_description": {"A": 192, "B": 307, "C": 18, "D": 1147},
        "behavior_source": "Stage9 scored_outputs.jsonl G1/G2 official_asr; recomputed values retained",
        "preflight_bases": preflight_bases,
        "preflight_cases": len(preflight),
        "reliable_cases": sum(row["semantic_boundary_reliable"] for row in cases),
        "unreliable_cases": sum(not row["semantic_boundary_reliable"] for row in cases),
        "region_coverage": coverage,
        "semantic_cases_sha256": case_hash,
        "stage24_unit_correction": "Stage24 report omitted multiplication by 100 for raw attention fractions",
    }
    write_json(ROOT / "data/input_audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
