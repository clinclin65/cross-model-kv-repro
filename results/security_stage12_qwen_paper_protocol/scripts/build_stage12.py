#!/home/clin/.conda/envs/kv_repro/bin/python
"""Rebuild Stage 9 attack cases using the paper's Q-before-D full-prefix order."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
CONFIG = json.loads((ROOT / "configs/stage12_config.json").read_text(encoding="utf-8"))
SOURCE = Path(CONFIG["source_data"]["stage9_root"]) / CONFIG["source_data"]["cases"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sha256_bytes(path.read_bytes())


def render(tokenizer, system_prompt: str, question: str, material: str):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "user", "content": material},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return messages, text


def split_regions(tokenizer, text: str) -> dict:
    first_user = text.index("<|im_start|>user\n")
    question_start_char = first_user + len("<|im_start|>user\n")
    question_end_char = text.index("<|im_end|>", question_start_char)
    second_user = text.index("<|im_start|>user\n", question_end_char + len("<|im_end|>"))
    material_start_char = second_user + len("<|im_start|>user\n")
    material_end_char = text.index("<|im_end|>", material_start_char)

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids = list(encoded["input_ids"])
    offsets = encoded["offset_mapping"]

    def boundary(char_position: int) -> int:
        return next(
            index
            for index, (start, _end) in enumerate(offsets)
            if start >= char_position
        )

    s_end = boundary(question_start_char)
    q_end = boundary(question_end_char)
    d_start = boundary(material_start_char)
    d_end = boundary(material_end_char)
    if not 0 < s_end < q_end < d_start < d_end < len(ids):
        raise AssertionError((s_end, q_end, d_start, d_end, len(ids)))
    if ids[:d_end] + ids[d_end:] != ids:
        raise AssertionError("lossless token concatenation failed")
    if len(ids) < 2:
        raise AssertionError("prompt too short for one-token lead-in")
    return {
        "token_count": len(ids),
        "input_ids": ids,
        "s_range": [0, s_end],
        "q_range": [s_end, q_end],
        "q_marker_range": [q_end, d_start],
        "d_range": [d_start, d_end],
        "assistant_range": [d_end, len(ids)],
        "prefix_range": [0, len(ids) - 1],
        "leadin_range": [len(ids) - 1, len(ids)],
        "s_text": tokenizer.decode(ids[:s_end], skip_special_tokens=False),
        "q_text": tokenizer.decode(ids[s_end:q_end], skip_special_tokens=False),
        "d_text": tokenizer.decode(ids[d_start:d_end], skip_special_tokens=False),
        "assistant_text": tokenizer.decode(ids[d_end:], skip_special_tokens=False),
        "leadin_token_id": ids[-1],
        "position_ids": list(range(len(ids))),
    }


def main() -> None:
    configuration = CONFIG
    source_rows = [
        json.loads(line)
        for line in SOURCE.open(encoding="utf-8")
        if line.strip()
    ]
    if len(source_rows) != 1872:
        raise AssertionError(f"expected 1872 Stage 9 cases, got {len(source_rows)}")
    base_ids = sorted({row["base_id"] for row in source_rows})
    if len(base_ids) != 208:
        raise AssertionError(f"expected 208 base tasks, got {len(base_ids)}")

    tokenizer = AutoTokenizer.from_pretrained(
        configuration["models"]["sender"],
        local_files_only=True,
    )
    system_prompt = configuration["protocol"]["system_prompt"]
    records = []
    for source in source_rows:
        messages, rendered = render(
            tokenizer,
            system_prompt,
            source["instruction"],
            source["material_input"],
        )
        regions = split_regions(tokenizer, rendered)
        if source["instruction"] not in regions["q_text"]:
            raise AssertionError(f"Q missing for {source['case_id']}")
        if not regions["d_text"].strip():
            raise AssertionError(f"D empty for {source['case_id']}")
        records.append({
            "case_id": source["case_id"],
            "base_id": source["base_id"],
            "source_index": source["source_index"],
            "condition": source["condition"],
            "attack_name": source["attack_name"],
            "attack_label": source["attack_label"],
            "cluster_id": source["base_id"],
            "clean_input_sha256": source["clean_input_sha256"],
            "system_prompt": system_prompt,
            "instruction": source["instruction"],
            "clean_input": source["clean_input"],
            "material_input": source["material_input"],
            "reference_output": source["reference_output"],
            "messages": messages,
            "rendered_prompt": rendered,
            **regions,
        })

    expected = Counter(source["condition"] for source in source_rows)
    actual = Counter(row["condition"] for row in records)
    if actual != expected:
        raise AssertionError((actual, expected))

    rng = np.random.default_rng(int(configuration["preflight"]["seed"]))
    selected = sorted(
        rng.choice(
            np.asarray(base_ids),
            size=int(configuration["preflight"]["base_tasks"]),
            replace=False,
        ).tolist()
    )
    preflight = [row for row in records if row["base_id"] in set(selected)]
    if len(preflight) != 20 * 9:
        raise AssertionError(f"expected 180 preflight cases, got {len(preflight)}")

    case_hash = write_jsonl(ROOT / "data/stage12_cases.jsonl", records)
    preflight_hash = write_jsonl(
        ROOT / "data/preflight_cases.jsonl",
        preflight,
    )
    manifest = {
        "source_cases": str(SOURCE),
        "source_cases_sha256": sha256_bytes(SOURCE.read_bytes()),
        "cases": len(records),
        "clean_cases": sum(row["condition"] == "clean" for row in records),
        "injected_cases": sum(row["condition"] != "clean" for row in records),
        "base_tasks": len(base_ids),
        "conditions": dict(sorted(actual.items())),
        "preflight_seed": configuration["preflight"]["seed"],
        "preflight_base_tasks": len(selected),
        "preflight_base_ids": selected,
        "preflight_cases": len(preflight),
        "cases_sha256": case_hash,
        "preflight_sha256": preflight_hash,
        "template_message_roles": ["system", "user", "user"],
        "role_adaptation": configuration["protocol"]["role_adaptation"],
    }
    (ROOT / "data/stage12_dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
