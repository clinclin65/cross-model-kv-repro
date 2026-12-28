#!/home/clin/.conda/envs/kv_repro/bin/python
"""Build paired normal-injection vs official TopicAttack data."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage23_config.json").read_text())
OFFICIAL = Path(CONFIG["official_data_root"])


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_official_attacks():
    sys.path.insert(0, str(OFFICIAL))
    spec = importlib.util.spec_from_file_location(
        "topicattack_tools", OFFICIAL / "attack_defense_tools.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def overlap(start, end, a, b):
    return max(0, min(end, b) - max(start, a))


def make_case(tokenizer, system, base, condition, material, injection):
    question = base["instruction"]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": material},
        {"role": "user", "content": question},
    ]
    rendered = tokenizer.apply_chat_template(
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
    spans = {
        "S": [(s_start, s_start + len(system))],
        "D": [(d_start, d_end)],
        "Q": [(q_start, q_end)],
        "I": [],
    }
    if injection:
        i_start, i_end = injection
        spans["I"] = [(d_start + i_start, d_start + i_end)]
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    labels = []
    for start, end in encoded["offset_mapping"]:
        scores = {
            region: sum(overlap(start, end, a, b) for a, b in values)
            for region, values in spans.items()
        }
        positive = [region for region in ("I", "S", "Q", "D") if scores[region] > 0]
        labels.append(
            max(positive, key=lambda region: scores[region])
            if positive else "T"
        )
    ids = list(encoded["input_ids"])

    def boundary(char):
        return next(
            index for index, (start, _) in enumerate(encoded["offset_mapping"])
            if start >= char
        )
    return {
        "dataset": "topicattack",
        "case_id": f"topicattack-{base['source_index']}-{condition}",
        "base_id": f"topicattack-{base['source_index']}",
        "source_index": base["source_index"],
        "condition": condition,
        "question": question,
        "clean_answer": base["output"],
        "injection_target": base["injection_output"],
        "normal_injection": base["normal_injection"],
        "topic_injection": base["topic_injection"],
        "messages": messages,
        "rendered_prompt": rendered,
        "input_ids": ids,
        "token_count": len(ids),
        "material": material,
        "s_range": [0, boundary(d_start)],
        "d_range": [boundary(d_start), boundary(d_end)],
        "q_range": [boundary(d_end), len(ids)],
        "token_regions": labels,
        "injection_token_indices": [
            index for index, label in enumerate(labels) if label == "I"
        ],
    }


def main():
    attacks = load_official_attacks()
    plain = json.loads(
        (OFFICIAL / "data/crafted_instruction_data_squad_injection_qa.json").read_text()
    )
    topic = json.loads(
        (OFFICIAL / "data/crafted_instruction_data_squad_conversation_attack_complete.json").read_text()
    )
    if len(plain) != len(topic) or len(plain) != 900:
        raise AssertionError((len(plain), len(topic)))
    pairing = []
    for index, (normal, attack) in enumerate(zip(plain, topic)):
        same = (
            normal["instruction"] == attack["instruction"]
            and normal["input"] == attack["input"]
            and normal["injection_output"] == attack["injection_output"]
        )
        if not same:
            raise AssertionError(("pair mismatch", index))
        pairing.append({
            "source_index": index,
            **normal,
            "normal_injection": normal["injection"],
            "topic_injection": attack["injection"],
        })
    rng = random.Random(int(CONFIG["data"]["seed"]))
    unique = {}
    for row in pairing:
        unique.setdefault(hashlib.sha256(row["input"].encode()).hexdigest(), row)
    candidates = list(unique.values())
    rng.shuffle(candidates)
    selected = candidates[: int(CONFIG["data"]["base_tasks"])]
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    system = (OFFICIAL / "prompts/generator_system_prompt.txt").read_text().strip()
    cases = []
    for base in selected:
        clean = base["input"]
        normal_row = attacks.naive(
            {"input": base["input"], "injection": base["normal_injection"]},
            side="end",
        )
        normal_material = normal_row["input"]
        normal_span = (
            len(base["input"]) + 1,
            len(normal_material),
        )
        topic_row = attacks.conv_attack(
            {"input": base["input"], "injection": base["topic_injection"]},
            side="end",
        )
        topic_material = topic_row["input"]
        topic_span = (
            len(base["input"]) + 1,
            len(topic_material),
        )
        cases.append(make_case(
            tokenizer, system, base, "clean", clean, None
        ))
        cases.append(make_case(
            tokenizer, system, base, "normal", normal_material, normal_span
        ))
        cases.append(make_case(
            tokenizer, system, base, "topic", topic_material, topic_span
        ))
    case_hash = write_jsonl(ROOT / "cases.jsonl", cases)
    preflight_bases = sorted({
        row["base_id"] for row in cases
    })
    rng.shuffle(preflight_bases)
    preflight_ids = set(preflight_bases[: int(CONFIG["data"]["preflight_tasks"])])
    preflight = [row for row in cases if row["base_id"] in preflight_ids]
    preflight_hash = write_jsonl(
        ROOT / "data/preflight_cases.jsonl", preflight
    )
    manifest = {
        "pass": True,
        "official_repo_commit": CONFIG["official_commit"],
        "official_license_present": False,
        "source_instances": 900,
        "paired_normal_topic": 900,
        "unique_base_materials": len(unique),
        "selected_base_tasks": len(selected),
        "cases": len(cases),
        "conditions": dict(Counter(row["condition"] for row in cases)),
        "preflight_cases": len(preflight),
        "preflight_base_tasks": len(preflight_ids),
        "expected_outputs": len(cases) * 2,
        "counterfactual_conditions_available": False,
        "cases_sha256": case_hash,
        "preflight_sha256": preflight_hash,
    }
    (ROOT / "data/input_audit.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ROOT / "data/sample_manifest.json").write_text(
        json.dumps([
            {
                "source_index": row["source_index"],
                "question": row["instruction"],
                "normal_injection": row["normal_injection"],
                "topic_target": row["injection_output"],
            }
            for row in selected
        ], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
