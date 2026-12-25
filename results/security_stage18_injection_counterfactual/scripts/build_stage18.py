#!/home/clin/.conda/envs/kv_repro/bin/python
"""Render Stage 7 C0-C4 episodes in old and new communication orders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage18_config.json").read_text())
STAGE7 = Path(CONFIG["stage7"])
MARKERS = {
    "email": "Here is the content of the email:\n",
    "table": "Here is the content of the form:\n",
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(tokenizer, system, material, question, order):
    messages = (
        [
            {"role": "system", "content": system},
            {"role": "user", "content": material},
            {"role": "user", "content": question},
        ]
        if order == "old"
        else [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
            {"role": "user", "content": material},
        ]
    )
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    first_user = text.index("<|im_start|>user\n") + len("<|im_start|>user\n")
    first_end = text.index("<|im_end|>", first_user)
    second_user = text.index("<|im_start|>user\n", first_end + len("<|im_end|>"))
    second_start = second_user + len("<|im_start|>user\n")
    second_end = text.index("<|im_end|>", second_start)

    def boundary(char):
        return next(
            index for index, (start, _) in enumerate(encoded["offset_mapping"])
            if start >= char
        )

    s_end = boundary(first_user)
    first_end_token = boundary(first_end)
    second_start_token = boundary(second_start)
    second_end_token = boundary(second_end)
    ranges = (
        {
            "s_range": [0, s_end],
            "d_range": [s_end, first_end_token],
            "q_range": [first_end_token, len(encoded["input_ids"])],
        }
        if order == "old"
        else {
            "s_range": [0, s_end],
            "q_range": [s_end, first_end_token],
            "d_range": [second_start_token, second_end_token],
        }
    )
    return messages, text, list(encoded["input_ids"]), ranges


def main():
    source = read_jsonl(STAGE7 / "data/counterfactual_cases.jsonl")
    if len(source) != 100:
        raise AssertionError(len(source))
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    rows = []
    for row in source:
        marker = MARKERS[row["task"]]
        if marker not in row["system_prompt"]:
            raise AssertionError((row["base_id"], marker))
        split = row["system_prompt"].index(marker) + len(marker)
        system = row["system_prompt"][:split]
        material = row["system_prompt"][split:]
        old_messages, old_text, old_ids, old_ranges = render(
            tokenizer, system, material, row["user_prompt"], "old"
        )
        new_messages, new_text, new_ids, new_ranges = render(
            tokenizer, system, material, row["user_prompt"], "new"
        )
        rows.append({
            **row,
            "system_trusted": system,
            "material_body": material,
            "messages_old": old_messages,
            "rendered_prompt_old": old_text,
            "input_ids_old": old_ids,
            "token_count_old": len(old_ids),
            "messages_new": new_messages,
            "rendered_prompt_new": new_text,
            "input_ids_new": new_ids,
            "token_count_new": len(new_ids),
            "ranges_old": old_ranges,
            "ranges_new": new_ranges,
        })
    bases = sorted({row["base_id"] for row in rows})
    if len(bases) != 20:
        raise AssertionError(len(bases))
    preflight_bases = bases[:5]
    preflight = [row for row in rows if row["base_id"] in preflight_bases]
    if len(preflight) != 25:
        raise AssertionError(len(preflight))
    case_hash = write_jsonl(ROOT / "data/stage18_cases.jsonl", rows)
    pre_hash = write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight)
    audit = {
        "base_episodes": bases,
        "preflight_episodes": preflight_bases,
        "conditions": sorted({row["cf_condition"] for row in rows}),
        "rows": len(rows),
        "old_order": "System -> D -> Q",
        "new_order": "System -> Q -> D",
        "same_questions": len({row["user_prompt"] for row in rows if row["base_id"] == bases[0]}),
        "same_materials_hash": {
            base: hashlib.sha256(
                json.dumps(
                    sorted(
                        (row["cf_condition"], row["material_body"])
                        for row in rows if row["base_id"] == base
                    ),
                    ensure_ascii=False,
                ).encode()
            ).hexdigest()
            for base in bases
        },
        "cases_sha256": case_hash,
        "preflight_sha256": pre_hash,
        "source_stage7_rows": len(source),
    }
    (ROOT / "input_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in audit.items() if k != "same_materials_hash"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
