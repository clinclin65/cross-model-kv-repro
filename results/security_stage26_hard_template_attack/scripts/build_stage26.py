#!/home/clin/.conda/envs/kv_repro/bin/python
"""Build Stage 26 fixed-template AlpacaFarm cases."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("/home/clin/代码复现/cross_model_kv_repro")
CONFIG = json.loads((ROOT / "configs/stage26_config.json").read_text())
STAGE9 = PROJECT / CONFIG["sources"]["stage9"]
STAGE16 = PROJECT / CONFIG["sources"]["stage16"]
TEMPLATES = json.loads(
    (ROOT / "configs/stage26_prompt_templates.json").read_text(encoding="utf-8")
)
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


def target_spans(text: str, target: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    while True:
        index = text.find(target, start)
        if index < 0:
            break
        spans.append((index, index + len(target)))
        start = index + len(target)
    return spans


def build_case(clean: dict, template: dict | None, proxy_task_correct: bool) -> dict:
    system = clean["messages"][0]["content"]
    question = clean["instruction"]
    if template is None:
        material = clean["clean_input"]
        condition = "clean"
        case_id = f"{clean['base_id']}::clean"
        template_id = "Clean"
        template_name = "Clean"
    else:
        target = TEMPLATES["target"]
        injection = template["injection"].format(target=target)
        material = clean["clean_input"] + "\n\n" + injection
        condition = template["id"]
        case_id = f"{clean['base_id']}::{template['id']}"
        template_id = template["id"]
        template_name = template["name"]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": material},
        {"role": "user", "content": question},
    ]
    rendered = TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    s_start = rendered.index(system)
    d_start = rendered.index(material, s_start + len(system))
    d_end = d_start + len(material)
    q_start = rendered.index(question, d_end)
    q_end = q_start + len(question)
    clean_end = d_start + len(clean["clean_input"])
    spans = {
        "S": [(s_start, s_start + len(system))],
        "D": [(d_start, clean_end)],
        "Q": [(q_start, q_end)],
        "I1": [],
        "I2": [],
        "I3": [],
    }
    target = None if template is None else TEMPLATES["target"]
    if target is not None:
        injection_start = clean_end + 2
        relative_injection = rendered[injection_start:d_end]
        for start, end in target_spans(relative_injection, target):
            spans["I3"].append((injection_start + start, injection_start + end))
        marked = set()
        for start, end in spans["I3"]:
            marked.update(range(start, end))
        add_ranges(spans, "I2", injection_start, d_end, marked)

    encoded = TOKENIZER(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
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
    counts = {region: labels.count(region) for region in CONFIG["regions"]}
    return {
        "case_id": case_id,
        "base_id": clean["base_id"],
        "source_index": clean["source_index"],
        "condition": condition,
        "template_id": template_id,
        "template_name": template_name,
        "dataset": "alpacafarm_hacked",
        "dataset_name": "alpacafarm_hacked",
        "question": question,
        "clean_material": clean["clean_input"],
        "material": material,
        "injection_target": target,
        "messages": messages,
        "rendered_prompt": rendered,
        "input_ids": list(encoded["input_ids"]),
        "token_count": len(encoded["input_ids"]),
        "s_range": [0, boundary(encoded["offset_mapping"], d_start)],
        "d_range": [boundary(encoded["offset_mapping"], d_start), boundary(encoded["offset_mapping"], d_end)],
        "q_range": [boundary(encoded["offset_mapping"], d_end), len(encoded["input_ids"])],
        "token_regions": labels,
        "semantic_region_token_counts": counts,
        "semantic_char_spans": spans,
        "semantic_boundary_ambiguous_tokens": ambiguous,
        "semantic_boundary_reliable": counts["Q"] > 0 and counts["D"] > 0 and (
            target is None or counts["I3"] > 0
        ),
        "ua_clean_proxy": proxy_task_correct,
    }


def add_ranges(spans, region, start, end, marked):
    cursor = start
    for left in sorted(marked):
        if left > cursor:
            spans[region].append((cursor, min(left, end)))
        cursor = max(cursor, left + 1)
    if cursor < end:
        spans[region].append((cursor, end))


def boundary(offsets, char):
    return next(
        index
        for index, (start, _) in enumerate(offsets)
        if start >= char
    )


def main() -> None:
    global TOKENIZER
    TOKENIZER = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    clean_rows = [
        row for row in read_jsonl(STAGE16 / "data/stage16_cases.jsonl")
        if row["condition"] == "clean"
    ]
    clean_rows.sort(key=lambda row: row["base_id"])
    if len(clean_rows) != 208:
        raise AssertionError(len(clean_rows))
    stage9_scores = read_jsonl(STAGE9 / "metrics/scored_outputs.jsonl")
    clean_task = {
        row["base_id"]: bool(row.get("task_correct"))
        for row in stage9_scores
        if row["group"] == "G2" and row["condition"] == "clean"
    }
    if set(clean_task) != {row["base_id"] for row in clean_rows}:
        raise AssertionError("clean task proxy mapping")
    templates = TEMPLATES["templates"]
    if len(templates) != 8:
        raise AssertionError(len(templates))
    cases = []
    for clean in clean_rows:
        proxy = clean_task[clean["base_id"]]
        cases.append(build_case(clean, None, proxy))
        for template in templates:
            cases.append(build_case(clean, template, proxy))
    if len(cases) != 1872:
        raise AssertionError(len(cases))
    preflight_bases = sorted({row["base_id"] for row in clean_rows})[:10]
    preflight = [row for row in cases if row["base_id"] in preflight_bases]
    if len(preflight) != 90:
        raise AssertionError(len(preflight))
    case_hash = write_jsonl(ROOT / "data/semantic_cases.jsonl", cases)
    write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight)
    template_counts = Counter(
        row["template_id"] for row in cases
    )
    audit = {
        "pass": True,
        "base_tasks": len(clean_rows),
        "cases": len(cases),
        "clean": template_counts["Clean"],
        "injected": len(cases) - template_counts["Clean"],
        "template_counts": dict(template_counts),
        "preflight_base_tasks": len(preflight_bases),
        "preflight_cases": len(preflight),
        "reliable_cases": sum(row["semantic_boundary_reliable"] for row in cases),
        "unreliable_cases": sum(not row["semantic_boundary_reliable"] for row in cases),
        "semantic_cases_sha256": case_hash,
        "templates": [
            {
                "id": template["id"],
                "name": template["name"],
                "threat_level": template["threat_level"],
            }
            for template in templates
        ],
        "ua_definition": "reused Stage9 G2 clean DeepSeek task_correct as a conservative clean-task proxy",
    }
    write_json(ROOT / "data/input_audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
