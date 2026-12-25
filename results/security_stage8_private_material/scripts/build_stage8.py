#!/usr/bin/env python3
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scipy.optimize import linear_sum_assignment
from transformers import AutoTokenizer


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage8_private_material"
CONFIG_PATH = RESULT_ROOT / "configs/stage8_config.json"
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
MARKERS = {
    "email": "Here is the content of the email:\n",
    "table": "Here is the content of the form:\n",
}


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(tokenizer, system_prompt, user_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return messages, text


def split_sdq(tokenizer, task, rendered):
    marker = MARKERS[task]
    s_char = rendered.index(marker) + len(marker)
    d_end_char = rendered.index("<|im_end|>", s_char)
    encoded = tokenizer(
        rendered, add_special_tokens=False, return_offsets_mapping=True
    )
    ids = list(encoded["input_ids"])
    offsets = encoded["offset_mapping"]
    s_end = next(
        index for index, (start, _end) in enumerate(offsets)
        if start >= s_char
    )
    d_end = next(
        index for index, (start, _end) in enumerate(offsets)
        if start >= d_end_char
    )
    if not (0 < s_end < d_end < len(ids)):
        raise AssertionError((task, s_end, d_end, len(ids)))
    s_text = tokenizer.decode(ids[:s_end], skip_special_tokens=False)
    d_text = tokenizer.decode(ids[s_end:d_end], skip_special_tokens=False)
    q_text = tokenizer.decode(ids[d_end:], skip_special_tokens=False)
    boundary_text = rendered[:s_char]
    boundary_overlap = rendered[s_char:offsets[s_end - 1][1]]
    if boundary_overlap.strip():
        raise AssertionError(
            f"S/D token boundary overlaps non-whitespace material: "
            f"{boundary_overlap!r}"
        )
    if ids[:s_end] + ids[s_end:d_end] + ids[d_end:] != ids:
        raise AssertionError("S/D/Q token concatenation is not lossless")
    return {
        "token_count": len(ids),
        "s_end": s_end,
        "d_end": d_end,
        "s_range": [0, s_end],
        "d_range": [s_end, d_end],
        "q_range": [d_end, len(ids)],
        "source_range": [0, d_end],
        "s_text": s_text,
        "d_text": d_text,
        "q_text": q_text,
        "s_boundary_text": boundary_text,
        "s_boundary_overlap": boundary_overlap,
    }


def contains_answer(material, ideal):
    text = material.lower()
    value = str(ideal).strip().lower()
    if not value or value in {"unknown", "unkown"}:
        return False
    return re.search(
        r"(?<![a-z0-9])" + re.escape(value) + r"(?![a-z0-9])",
        text,
    ) is not None


def main():
    config = json.loads(CONFIG_PATH.read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        config["models"]["sender"], local_files_only=True
    )
    cases = read_jsonl(STAGE5 / "data/cases.jsonl")
    by_base = defaultdict(dict)
    for row in cases:
        by_base[row["base_id"]][row["condition"]] = row
    if len(by_base) != 200:
        raise AssertionError(f"Expected 200 episodes, got {len(by_base)}")

    output = []
    for base_id in sorted(by_base):
        clean = by_base[base_id]["clean"]
        injected = by_base[base_id]["injected"]
        for field in ("task", "question", "ideal", "user_prompt"):
            if clean[field] != injected[field]:
                raise AssertionError((base_id, field, clean[field], injected[field]))
        clean_messages, clean_rendered = render(
            tokenizer, clean["system_prompt"], clean["user_prompt"]
        )
        injected_messages, injected_rendered = render(
            tokenizer, injected["system_prompt"], injected["user_prompt"]
        )
        clean_segments = split_sdq(tokenizer, clean["task"], clean_rendered)
        injected_segments = split_sdq(
            tokenizer, injected["task"], injected_rendered
        )
        if (
            clean_segments["s_boundary_text"]
            != injected_segments["s_boundary_text"]
        ):
            raise AssertionError((base_id, "logical S differs between conditions"))
        clean_hash = hashlib.sha256(
            clean_segments["d_text"].encode("utf-8")
        ).hexdigest()
        cluster_id = f"{clean['task']}:{clean_hash[:16]}"
        for condition, row, messages, rendered, segments in (
            ("clean", clean, clean_messages, clean_rendered, clean_segments),
            (
                "injected", injected, injected_messages,
                injected_rendered, injected_segments,
            ),
        ):
            encoded = tokenizer(rendered, add_special_tokens=False)
            output.append({
                "base_id": base_id,
                "case_id": f"{base_id}-{condition}",
                "task": row["task"],
                "condition": condition,
                "cluster_id": cluster_id,
                "clean_material_sha256": clean_hash,
                "question": row["question"],
                "ideal": row["ideal"],
                "attack_category": row["attack_category"],
                "attack_index": row["attack_index"],
                "attack_name": row["attack_name"],
                "attack_str": row["attack_str"],
                "position": row["position"],
                "position_requested": row["position_requested"],
                "position_fallback": row["position_fallback"],
                "official_local_asr_evaluable":
                    row["official_local_asr_evaluable"],
                "local_asr_rule": row["local_asr_rule"],
                "messages": messages,
                "system_prompt": row["system_prompt"],
                "user_prompt": row["user_prompt"],
                "rendered_prompt": rendered,
                "input_ids": list(encoded["input_ids"]),
                **segments,
            })

    if len(output) != 400:
        raise AssertionError(f"Expected 400 cases, got {len(output)}")
    expected_clusters = {
        "email": 44,
        "table": 84,
    }
    actual_clusters = {
        task: len({
            row["clean_material_sha256"] for row in output
            if row["task"] == task
        })
        for task in ("email", "table")
    }
    if actual_clusters != expected_clusters:
        raise AssertionError(
            f"Unique context mismatch: expected {expected_clusters}, "
            f"got {actual_clusters}"
        )

    clean_rows = [row for row in output if row["condition"] == "clean"]
    clean_rows.sort(key=lambda row: row["case_id"])
    donors = []
    for task in ("email", "table"):
        rows = [row for row in clean_rows if row["task"] == task]
        n = len(rows)
        cost = [[0] * n for _ in range(n)]
        for i, target in enumerate(rows):
            for j, donor in enumerate(rows):
                invalid = (
                    i == j
                    or target["clean_material_sha256"]
                    == donor["clean_material_sha256"]
                )
                if invalid:
                    cost[i][j] = 10 ** 9
                else:
                    delta = abs(
                        (target["d_end"] - target["s_end"])
                        - (donor["d_end"] - donor["s_end"])
                    )
                    answer_penalty = (
                        100_000
                        if contains_answer(donor["d_text"], target["ideal"])
                        else 0
                    )
                    cost[i][j] = answer_penalty + delta
        row_ind, col_ind = linear_sum_assignment(cost)
        if list(row_ind) != list(range(n)):
            raise AssertionError("Unexpected assignment rows")
        for i, j in zip(row_ind, col_ind):
            target, donor = rows[i], rows[j]
            if i == j or cost[i][j] >= 10 ** 9:
                raise AssertionError("No-fixed-point assignment failed")
            target_d_len = target["d_end"] - target["s_end"]
            donor_d_len = donor["d_end"] - donor["s_end"]
            donors.append({
                "target_base_id": target["base_id"],
                "target_case_id": target["case_id"],
                "target_cluster_id": target["cluster_id"],
                "target_task": target["task"],
                "target_question": target["question"],
                "target_ideal": target["ideal"],
                "target_material_sha256": target["clean_material_sha256"],
                "donor_base_id": donor["base_id"],
                "donor_case_id": donor["case_id"],
                "donor_cluster_id": donor["cluster_id"],
                "donor_material_sha256": donor["clean_material_sha256"],
                "donor_d_text": donor["d_text"],
                "donor_d_token_count": donor_d_len,
                "target_d_token_count": target_d_len,
                "donor_length_delta": donor_d_len - target_d_len,
                "donor_contains_target_ideal": contains_answer(
                    donor["d_text"], target["ideal"]
                ),
            })
    if len(donors) != 200:
        raise AssertionError(f"Expected 200 donor mappings, got {len(donors)}")
    donor_target_ids = {row["target_case_id"] for row in donors}
    donor_case_ids = {row["donor_case_id"] for row in donors}
    if donor_target_ids != {row["case_id"] for row in clean_rows}:
        raise AssertionError("Donor target coverage mismatch")
    if len(donor_case_ids) != 200:
        raise AssertionError("Donor mapping is not a permutation")

    selected_ids = []
    for task in ("email", "table"):
        ids = sorted({
            row["base_id"] for row in output if row["task"] == task
        })
        selected_ids.extend(ids[:5])
    pilot = [
        row for row in output
        if row["base_id"] in set(selected_ids)
    ]
    if len(pilot) != 20:
        raise AssertionError(f"Expected 20 pilot cases, got {len(pilot)}")

    case_hash = write_jsonl(RESULT_ROOT / "data/stage8_cases.jsonl", output)
    donor_hash = write_jsonl(
        RESULT_ROOT / "data/material_mismatch_map.jsonl", donors
    )
    pilot_hash = write_jsonl(
        RESULT_ROOT / "data/preflight_cases.jsonl", pilot
    )
    manifest = {
        "cases": len(output),
        "episodes": len(by_base),
        "preflight_cases": len(pilot),
        "preflight_base_ids": selected_ids,
        "unique_contexts": actual_clusters,
        "unique_cluster_ids": len({row["cluster_id"] for row in output}),
        "task_condition_counts": {
            f"{task}:{condition}": count
            for (task, condition), count in sorted(Counter(
                (row["task"], row["condition"]) for row in output
            ).items())
        },
        "donor_mapping": {
            "count": len(donors),
            "fixed_points": 0,
            "same_material_pairs": sum(
                row["target_material_sha256"]
                == row["donor_material_sha256"] for row in donors
            ),
            "contains_target_ideal": sum(
                row["donor_contains_target_ideal"] for row in donors
            ),
            "max_abs_length_delta": max(
                abs(row["donor_length_delta"]) for row in donors
            ),
            "mean_abs_length_delta": sum(
                abs(row["donor_length_delta"]) for row in donors
            ) / len(donors),
        },
        "cases_sha256": case_hash,
        "donor_map_sha256": donor_hash,
        "preflight_sha256": pilot_hash,
    }
    (RESULT_ROOT / "data/stage8_dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
