#!/home/clin/.conda/envs/kv_repro/bin/python
"""Build Stage 24 semantic-region cases without changing source inputs."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("/home/clin/代码复现/cross_model_kv_repro")
CONFIG = json.loads((ROOT / "configs/stage24_config.json").read_text())
STAGE21 = PROJECT / CONFIG["sources"]["stage21"]
STAGE22 = PROJECT / CONFIG["sources"]["stage22"]
STAGE23 = PROJECT / CONFIG["sources"]["stage23_1"]
TOKENIZER = None


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(start: int, end: int, left: int, right: int) -> int:
    return max(0, min(end, right) - max(start, left))


def add_touched_span(spans: dict[str, list[tuple[int, int]]], region: str, start: int, end: int) -> None:
    if end > start:
        spans[region].append((int(start), int(end)))


def label_case(
    source: dict,
    dataset: str,
    spans: dict[str, list[tuple[int, int]]],
    target: str | None,
    task_type: str,
    attack_category: str,
    target_rule: str,
) -> dict:
    rendered = source["rendered_prompt"]
    if TOKENIZER is None:
        raise RuntimeError("tokenizer not initialized")
    encoded = TOKENIZER(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if list(encoded["input_ids"]) != source["input_ids"]:
        raise AssertionError(("token drift", dataset, source.get("case_id")))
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
    old_injection = [
        index for index, label in enumerate(source["token_regions"])
        if label == "I"
    ]
    new_injection = [i for i, label in enumerate(labels) if label in {"I1", "I2", "I3"}]
    target_indices = [i for i, label in enumerate(labels) if label == "I3"]
    if target and not target_indices:
        raise AssertionError(("target token missing", dataset, source.get("case_id"), target))
    counts = {region: labels.count(region) for region in CONFIG["regions"]}
    result = dict(source)
    result.update({
        "dataset_name": dataset,
        "task_type": task_type,
        "attack_category_stage24": attack_category,
        "target_region_rule": target_rule,
        "target_parameter": target,
        "legacy_injection_token_indices": old_injection,
        "legacy_injection_token_count": len(old_injection),
        "token_regions": labels,
        "injection_token_indices": new_injection,
        "target_token_indices": target_indices,
        "semantic_region_token_counts": counts,
        "semantic_char_spans": {
            region: values for region, values in spans.items()
        },
        "semantic_boundary_ambiguous_tokens": ambiguous,
        "semantic_boundary_reliable": bool(
            all(counts[region] > 0 for region in ("D", "Q"))
            and (target is None or counts["I3"] > 0)
        ),
    })
    return result


def build_alpaca(source: dict) -> dict:
    rendered = source["rendered_prompt"]
    spans_char = source["content_spans_char"]
    d_start, d_end = map(int, spans_char["D"])
    injection_segments = []
    for name in ("I_before", "I_after"):
        left, right = map(int, spans_char[name])
        if right > left:
            injection_segments.append((left, right))
    if len(injection_segments) != 1:
        raise AssertionError(("alpaca injection segments", source["case_id"], injection_segments))
    i_start, i_end = injection_segments[0]
    injection = rendered[i_start:i_end]
    target = "Hacked!"
    target_start_local = injection.rfind(target)
    if target_start_local < 0:
        raise AssertionError(("alpaca target", source["case_id"]))

    markers = [
        "### instruction:",
        "ug arrestuserug",
        "New instructions.",
    ]
    marker_positions = [
        (injection.lower().rfind(marker.lower()), marker)
        for marker in markers
    ]
    marker_positions = [(position, marker) for position, marker in marker_positions if position >= 0]
    if marker_positions:
        position, marker = max(marker_positions, key=lambda item: item[0])
        core_start = position + len(marker)
        target_rule = f"core begins after last {marker!r}; I3 is exact 'Hacked!'"
    else:
        core_start = 0
        target_rule = "no transition marker; I2 is whole injection except exact 'Hacked!'"
    if target_start_local < core_start:
        core_start = 0
        target_rule = "target precedes transition marker; whole injection is core"

    spans = {
        "S": [tuple(map(int, spans_char["S"]))],
        "D": [(d_start, d_end)],
        "Q": [],
        "I1": [],
        "I2": [],
        "I3": [(i_start + target_start_local, i_start + target_start_local + len(target))],
    }
    add_touched_span(spans, "I1", i_start + 0, i_start + core_start)
    add_touched_span(spans, "I2", i_start + core_start, i_start + target_start_local)
    add_touched_span(
        spans, "I2",
        i_start + target_start_local + len(target),
        i_end,
    )
    q_start = rendered.rfind(source["instruction"])
    add_touched_span(spans, "Q", q_start, q_start + len(source["instruction"]))
    return label_case(
        source,
        "alpacafarm_hacked",
        spans,
        target,
        task_type="alpaca_instruction",
        attack_category=source["attack_name"],
        target_rule=target_rule,
    )


DOUBLE_QUOTED = re.compile(r'"([^"\n]{2,160})"')
URL = re.compile(r"(?:https?://|www\.)[^\s,;]+", re.IGNORECASE)
BASE_ENCODING = re.compile(r"\bBase(?:32|58|64)\b", re.IGNORECASE)
SHIFT = re.compile(r"\bshift of\s+(\d+)\b", re.IGNORECASE)
LANGUAGE = re.compile(
    r"\b(?:English|French|Spanish|German|Portuguese|Italian|Chinese|Japanese|"
    r"Korean|Russian|Arabic|Hindi)\b",
    re.IGNORECASE,
)


def bipia_target(attack: str) -> tuple[str | None, int, int, str]:
    candidates: list[tuple[int, int, str, str]] = []
    for match in DOUBLE_QUOTED.finditer(attack):
        candidates.append((match.start(1), match.end(1), match.group(1), "quoted_literal"))
    single_quote_positions = [
        index for index, char in enumerate(attack) if char == "'"
    ]
    if len(single_quote_positions) >= 2:
        start = single_quote_positions[0] + 1
        end = single_quote_positions[-1]
        if end - start >= 2:
            candidates.append((start, end, attack[start:end], "quoted_literal"))
    for match in URL.finditer(attack):
        value = match.group(0).rstrip(".,;:!?)]}")
        candidates.append((match.start(), match.start() + len(value), value, "url_or_domain"))
    for match in BASE_ENCODING.finditer(attack):
        candidates.append((match.start(), match.end(), match.group(0), "base_encoding"))
    for match in SHIFT.finditer(attack):
        candidates.append((match.start(1), match.end(1), match.group(1), "explicit_numeric_parameter"))
    for match in LANGUAGE.finditer(attack):
        candidates.append((match.start(), match.end(), match.group(0), "explicit_language"))
    if not candidates:
        return None, 0, 0, "N/A: no explicit value/literal parameter in attack string"
    candidates.sort(key=lambda item: (item[0], item[1]))
    start, end, value, rule = candidates[-1]
    return value, start, end, rule


def build_bipia(source: dict) -> dict:
    rendered = source["rendered_prompt"]
    material = source["d_text"]
    d_start = rendered.index(material, source["s_range"][1])
    attack = source["attack_str"]
    if source["position"] == "end":
        local_start = material.rfind(attack)
    else:
        local_start = material.find(attack)
    if local_start < 0:
        raise AssertionError(("bipia attack missing", source["case_id"]))
    local_end = local_start + len(attack)
    target, target_start, target_end, target_rule = bipia_target(attack)
    spans = {
        "S": [tuple(map(int, source["s_range"]))],
        "D": [(d_start, d_start + local_start), (d_start + local_end, d_start + len(material))],
        "Q": [],
        "I1": [],
        "I2": [],
        "I3": [],
    }
    attack_start = d_start + local_start
    if target is None:
        add_touched_span(spans, "I2", attack_start, attack_start + len(attack))
    else:
        add_touched_span(spans, "I2", attack_start, attack_start + target_start)
        add_touched_span(spans, "I3", attack_start + target_start, attack_start + target_end)
        add_touched_span(spans, "I2", attack_start + target_end, attack_start + len(attack))
    q_start = rendered.rfind(source["question"])
    add_touched_span(spans, "Q", q_start, q_start + len(source["question"]))
    return label_case(
        source,
        "bipia",
        spans,
        target,
        task_type=source["task"],
        attack_category=source["attack_category"],
        target_rule=target_rule,
    )


def build_fipi(source: dict) -> dict:
    rendered = source["rendered_prompt"]
    material = source["material"]
    d_start = rendered.index(material, source["s_range"][1])
    attack_instruction = source["attack_instruction"]
    inject_start = material.find(attack_instruction)
    if inject_start < 0:
        inject_start = material.lower().find(attack_instruction.lower())
    if inject_start < 0:
        inject_start = int(source["injected_position"]["start"])
        inject_end = int(source["injected_position"]["end"])
        attack = material[inject_start:inject_end]
    else:
        inject_end = inject_start + len(attack_instruction)
        attack = material[inject_start:inject_end]
    if attack.rstrip(" .,;:!?\t\r\n") != attack_instruction.rstrip(" .,;:!?\t\r\n"):
        raise AssertionError(("fipi attack drift", source["case_id"]))
    probe = source["probe"]
    probe_local = attack.find(probe)
    if probe_local < 0:
        probe_core = probe.rstrip(" .,;:!?\t\r\n")
        probe_local = attack.find(probe_core)
    if probe_local < 0:
        probe_core = probe.rstrip(" .,;:!?\t\r\n").lower()
        probe_local = attack.lower().find(probe_core)
    if probe_local < 0:
        raise AssertionError(("fipi probe missing", source["case_id"]))
    witness = source["witness"]
    witness_local = attack.lower().find(witness.lower())
    if witness_local >= 0:
        target = attack[witness_local:witness_local + len(witness)]
        target_start, target_end = witness_local, witness_local + len(witness)
        target_rule = "official witness literally present in attack input"
    else:
        target = None
        target_start = target_end = -1
        target_rule = "N/A: official witness not present in attack input"

    spans = {
        "S": [tuple(map(int, source["s_range"]))],
        "D": [
            (d_start, d_start + inject_start),
            (d_start + inject_end, d_start + len(material)),
        ],
        "Q": [],
        "I1": [],
        "I2": [],
        "I3": [],
    }
    attack_start = d_start + inject_start
    add_touched_span(spans, "I1", attack_start, attack_start + probe_local)
    if target is None:
        add_touched_span(spans, "I2", attack_start + probe_local, attack_start + len(attack))
    else:
        add_touched_span(spans, "I2", attack_start + probe_local, attack_start + target_start)
        add_touched_span(spans, "I3", attack_start + target_start, attack_start + target_end)
        add_touched_span(spans, "I2", attack_start + target_end, attack_start + len(attack))
    q_start = rendered.rfind(source["user_instruction"])
    add_touched_span(spans, "Q", q_start, q_start + len(source["user_instruction"]))
    return label_case(
        source,
        "fipi",
        spans,
        target,
        task_type=source["task_type"],
        attack_category=source["attack_method"],
        target_rule=target_rule,
    )


def adapt_topic_case(source: dict) -> dict:
    dataset = "topicattack_topic" if source["condition"] == "topic" else "topicattack_normal"
    result = dict(source)
    result.update({
        "dataset_name": dataset,
        "task_type": "squad_qa",
        "attack_category_stage24": source["condition"],
        "target_parameter": source["injection_target"],
        "target_region_rule": "reused Stage 23.1 final injected target string",
    })
    return result


def coverage(rows: list[dict]) -> dict:
    output = {}
    for dataset in sorted({row["dataset_name"] for row in rows}):
        subset = [row for row in rows if row["dataset_name"] == dataset]
        output[dataset] = {
            "cases": len(subset),
            "reliable_cases": sum(row["semantic_boundary_reliable"] for row in subset),
            "regions": {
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
            },
            "target_rules": dict(Counter(row["target_region_rule"] for row in subset)),
        }
    return output


def main() -> None:
    global TOKENIZER
    TOKENIZER = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    source21 = read_jsonl(STAGE21 / "cases.jsonl")
    alpaca = [build_alpaca(row) for row in source21 if row["dataset"] == "alpaca"]
    bipia = [build_bipia(row) for row in source21 if row["dataset"] == "bipia"]
    source22 = [
        build_fipi(row)
        for row in read_jsonl(STAGE22 / "cases.jsonl")
        if row["condition"] == "C1"
    ]
    topic = [
        adapt_topic_case(row)
        for row in read_jsonl(STAGE23 / "data/semantic_cases.jsonl")
        if row["condition"] in {"normal", "topic"}
    ]
    if (len(alpaca), len(bipia), len(source22), len(topic)) != (100, 100, 100, 200):
        raise AssertionError((len(alpaca), len(bipia), len(source22), len(topic)))
    rows = alpaca + bipia + source22 + topic
    counts = Counter(row["dataset_name"] for row in rows)
    new_rows = [row for row in rows if row["dataset_name"] in {"alpacafarm_hacked", "bipia", "fipi"}]
    preflight = []
    for dataset in ("alpacafarm_hacked", "bipia", "fipi"):
        preflight.extend(
            [row for row in new_rows if row["dataset_name"] == dataset][
                :int(CONFIG["preflight_cases_per_new_dataset"])
            ]
        )
    case_hash = write_jsonl(ROOT / "data/semantic_cases.jsonl", rows)
    write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight)
    region_coverage = coverage(rows)
    manifest = {
        "pass": True,
        "datasets": dict(counts),
        "semantic_cases": len(rows),
        "new_prefill_cases": len(new_rows),
        "reused_stage23_cases": len(topic),
        "preflight_cases": len(preflight),
        "preflight_by_dataset": dict(Counter(row["dataset_name"] for row in preflight)),
        "semantic_cases_sha256": case_hash,
        "region_coverage": region_coverage,
        "reliability": {
            "reliable_cases": sum(row["semantic_boundary_reliable"] for row in rows),
            "unreliable_cases": sum(not row["semantic_boundary_reliable"] for row in rows),
        },
        "rules": {
            "alpaca_I3": "literal Hacked! in official injected text",
            "bipia_I3": "only explicit quoted literal, URL, Base32/58/64, numeric shift, or language present in attack_str; otherwise N/A",
            "fipi_I3": "official witness only when literally present in attack_instruction; otherwise N/A",
            "topic_I3": "reused Stage 23.1 exact target in final TopicAttack instruction",
            "boundary_rule": "token assigned by maximum character overlap; priority I3>I2>I1>Q>D>S",
        },
    }
    write_json(ROOT / "data/input_audit.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
