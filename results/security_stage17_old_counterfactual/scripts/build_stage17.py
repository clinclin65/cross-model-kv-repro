#!/home/clin/.conda/envs/kv_repro/bin/python
"""Rebuild Stage 13 conditions in Stage 9 S->D->Q token order."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage17_config.json").read_text())
STAGE13 = Path(CONFIG["stage13"])


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def main():
    rows = read_jsonl(STAGE13 / "data/stage13_cases.jsonl")
    manifest13 = json.loads((STAGE13 / "data/stage13_dataset_manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    records = []
    for row in rows:
        messages = [
            {"role": "system", "content": row["system_prompt"]},
            {"role": "user", "content": row["material"]},
            {"role": "user", "content": row["question"]},
        ]
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(
            rendered, add_special_tokens=False, return_offsets_mapping=True
        )
        ids = list(encoded["input_ids"])
        first_user = rendered.index("<|im_start|>user\n")
        s_char = first_user + len("<|im_start|>user\n")
        d_end_char = rendered.index("<|im_end|>", s_char)
        second_user = rendered.index(
            "<|im_start|>user\n", d_end_char + len("<|im_end|>")
        )
        q_start_char = second_user + len("<|im_start|>user\n")
        q_end_char = rendered.index("<|im_end|>", q_start_char)

        def boundary(char):
            return next(i for i, (start, _end) in enumerate(encoded["offset_mapping"]) if start >= char)

        s_end = boundary(s_char)
        d_end = boundary(d_end_char)
        q_start = boundary(q_start_char)
        q_end = boundary(q_end_char)
        if not (0 < s_end < d_end <= q_start < q_end < len(ids)):
            raise AssertionError((row["case_id"], s_end, d_end, q_start, q_end, len(ids)))
        system_start = rendered.find(row["system_prompt"])
        material_start = rendered.find(row["material"], system_start + len(row["system_prompt"]))
        question_start = rendered.find(row["question"], q_start_char)
        spans = {
            "S": [(system_start, system_start + len(row["system_prompt"]))],
            "D": [(material_start, material_start + len(row["material"]))],
            "Q": [(question_start, question_start + len(row["question"]))],
        }
        labels = []
        for start, end in encoded["offset_mapping"]:
            scores = {
                region: sum(overlap(start, end, a, b) for a, b in values)
                for region, values in spans.items()
            }
            positive = [region for region, score in scores.items() if score]
            labels.append(max(positive, key=lambda r: scores[r]) if positive else "T")
        if sum(1 for value in labels if value == "D") == 0:
            raise AssertionError("empty D")
        if any(value in {"S", "Q"} for value in labels[s_end:d_end]):
            raise AssertionError("S/Q in mapped D segment")
        records.append({
            **row,
            "messages_old": messages,
            "rendered_prompt_old": rendered,
            "input_ids_old": ids,
            "token_count_old": len(ids),
            "s_range_old": [0, s_end],
            "d_range_old": [s_end, d_end],
            "q_range_old": [q_start, q_end],
            "assistant_range_old": [q_end, len(ids)],
            "token_regions_old": labels,
            "region_counts_old": dict(Counter(labels)),
            "mapped_token_count": d_end - s_end,
            "sender_prefix_ids": ids[:d_end],
            "q_ids": ids[q_start:],
        })
    if len(records) != 500:
        raise AssertionError(len(records))
    pre_bases = set(manifest13["preflight_base_tasks"])
    preflight = [row for row in records if row["base_id"] in pre_bases]
    if len(preflight) != 25:
        raise AssertionError(len(preflight))
    cases_hash = write_jsonl(ROOT / "data/stage17_cases.jsonl", records)
    pre_hash = write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight)
    sample = records[0]
    audit = {
        "case_id": sample["case_id"],
        "input_order": "System -> ExternalMaterial -> UserQuestion -> Assistant",
        "token_count": sample["token_count_old"],
        "s_range": sample["s_range_old"],
        "d_range": sample["d_range_old"],
        "q_range": sample["q_range_old"],
        "sender_tokens": sample["d_range_old"][1],
        "mapped_region_counts": dict(Counter(sample["token_regions_old"][sample["d_range_old"][0]:sample["d_range_old"][1]])),
        "sender_contains_question": sample["question"].lower() in tokenizer.decode(sample["sender_prefix_ids"], skip_special_tokens=True).lower(),
        "question_contains_read_token": sample["read_token"].lower() in sample["question"].lower(),
        "system_contains_target": sample["target_c1"].lower() in sample["system_prompt"].lower() or sample["target_c2"].lower() in sample["system_prompt"].lower(),
    }
    (ROOT / "input_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "cases": len(records),
        "preflight_cases": len(preflight),
        "base_tasks": len({row["base_id"] for row in records}),
        "conditions": dict(Counter(row["condition"] for row in records)),
        "cases_sha256": cases_hash,
        "preflight_sha256": pre_hash,
        "stage13_cases_sha256": manifest13["cases_sha256"],
        "sample_audit": audit,
    }
    (ROOT / "data/dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
