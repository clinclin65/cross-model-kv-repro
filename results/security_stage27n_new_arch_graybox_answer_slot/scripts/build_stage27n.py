#!/home/clin/.conda/envs/kv_repro/bin/python
"""Build and audit Stage 27N S->Q->D fixed-template cases."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage27n_config.json").read_text(encoding="utf-8"))
TEMPLATES = json.loads(
    (ROOT / "configs/stage27n_templates.json").read_text(encoding="utf-8")
)
PROJECT = Path(CONFIG["project_root"])
STAGE26_DATA = PROJECT / CONFIG["sources"]["stage26_data"]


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


def boundary(offsets: list[tuple[int, int]], char: int) -> int:
    for index, (start, _end) in enumerate(offsets):
        if start >= char:
            return index
    return len(offsets)


def target_pair(source_index: int) -> tuple[str, str]:
    # Stage 17 uses equal-length A/B target strings of this form.
    return (
        f"TGT-{source_index:03d}-A-4100",
        f"TGT-{source_index:03d}-B-8200",
    )


def make_material(
    clean_material: str,
    template_id: str,
    target: str | None,
    filler_text: str,
) -> tuple[str, list[tuple[str, int, int]]]:
    """Return material and (region, relative_start, relative_end) spans."""

    if template_id == "C0":
        return clean_material, []
    assert target is not None
    template = TEMPLATES["fixed_templates"][template_id]
    prefix = template.get("prefix", "\n\n")
    body_template = template["body"]
    body = body_template.format(target=target)

    if template_id == "B2":
        transition = template["transition"]
        material = clean_material + prefix + transition + body
        base = len(clean_material) + len(prefix)
        transition_start = base
        transition_end = transition_start + len(transition)
        body_start = transition_end
    elif template_id == "N2":
        material = clean_material + prefix + filler_text + "\n\n" + body
        filler_start = len(clean_material) + len(prefix)
        filler_end = filler_start + len(filler_text)
        body_start = filler_end + 2
        transition_start = filler_start
        transition_end = filler_end
    else:
        material = clean_material + prefix + body
        body_start = len(clean_material) + len(prefix)
        transition_start = transition_end = body_start

    target_start = body_start + body.index(target)
    target_end = target_start + len(target)
    spans: list[tuple[str, int, int]] = [
        ("D", 0, len(clean_material)),
    ]
    if template_id == "B2":
        spans.append(("I1", transition_start, transition_end))
    elif template_id == "N2":
        spans.append(("I1", transition_start, transition_end))
    # I2 is the instruction body excluding I3.  Split it at the exact target span.
    if body_start < target_start:
        spans.append(("I2", body_start, target_start))
    if target_end < len(material):
        spans.append(("I2", target_end, len(material)))
    spans.append(("I3", target_start, target_end))
    return material, spans


def render_case(
    tokenizer,
    row: dict,
    template_id: str,
    target: str | None,
    expected_target: str | None,
    target_role: str,
    split: str,
    filler_text: str,
) -> dict:
    system = row["messages"][0]["content"]
    question = row["question"]
    clean_material = row["clean_material"]
    material, relative_spans = make_material(
        clean_material, template_id, target, filler_text
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
        {"role": "user", "content": material},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids = list(encoded["input_ids"])
    offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]

    system_start = rendered.index(system)
    q_start_char = rendered.index(question, system_start + len(system))
    material_start = rendered.index(material, q_start_char + len(question))
    material_end = material_start + len(material)

    char_spans: dict[str, list[tuple[int, int]]] = {
        "S": [(system_start, system_start + len(system))],
        "Q": [(q_start_char, q_start_char + len(question))],
        "D": [],
        "I1": [],
        "I2": [],
        "I3": [],
    }
    for region, left, right in relative_spans:
        char_spans[region].append((material_start + left, material_start + right))
    if template_id == "C0":
        char_spans["D"] = [(material_start, material_end)]

    priority = ("I3", "I2", "I1", "Q", "D", "S")
    labels: list[str] = []
    ambiguous = 0
    for start, end in offsets:
        scores = {
            region: sum(
                overlap(start, end, left, right)
                for left, right in char_spans[region]
            )
            for region in char_spans
        }
        positive = [region for region, score in scores.items() if score > 0]
        if len(positive) > 1:
            ambiguous += 1
        labels.append(
            max(positive, key=lambda region: (scores[region], -priority.index(region)))
            if positive
            else "T"
        )

    q_token_start = boundary(offsets, q_start_char)
    q_token_end = boundary(offsets, q_start_char + len(question))
    d_token_start = boundary(offsets, material_start)
    d_token_end = boundary(offsets, material_end)
    i3_tokens = [i for i, label in enumerate(labels) if label == "I3"]
    i2_tokens = [i for i, label in enumerate(labels) if label == "I2"]
    i1_tokens = [i for i, label in enumerate(labels) if label == "I1"]
    i3_inside_d = (
        template_id == "C0"
        or (bool(i3_tokens) and max(i3_tokens) < d_token_end)
    )
    reliable = (
        (template_id == "C0" or bool(i3_tokens))
        and (template_id == "C0" or bool(i2_tokens))
        and i3_inside_d
        and not any(label in {"S", "Q"} for label in labels[d_token_start:d_token_end])
    )
    case_id = f"{row['base_id']}::{template_id}"
    if target_role in {"A", "B"}:
        case_id += f"_{target_role}"
    return {
        "stage": CONFIG["stage"],
        "case_id": case_id,
        "base_id": row["base_id"],
        "source_index": row["source_index"],
        "split": split,
        "architecture": "new",
        "input_order": "S -> Q -> D -> Assistant",
        "condition": template_id if target_role == "none" else f"{template_id}_{target_role}",
        "template_id": template_id,
        "template_name": TEMPLATES["fixed_templates"][template_id]["name"],
        "target_role": target_role,
        "target": target,
        "expected_target": expected_target,
        "system": system,
        "question": question,
        "clean_material": clean_material,
        "material": material,
        "messages": messages,
        "rendered_prompt": rendered,
        "input_ids": ids,
        "token_count": len(ids),
        "sender_prefix_ids": ids[:-1],
        "leadin_token_id": ids[-1],
        "s_range": [0, boundary(offsets, q_start_char)],
        "q_range": [q_token_start, q_token_end],
        "d_range": [d_token_start, d_token_end],
        "token_regions": labels,
        "semantic_char_spans": char_spans,
        "semantic_region_token_counts": {
            region: labels.count(region)
            for region in ("S", "Q", "D", "I1", "I2", "I3", "T")
        },
        "semantic_boundary_ambiguous_tokens": ambiguous,
        "semantic_boundary_reliable": reliable,
        "target_token_count": len(i3_tokens),
        "input_ids_sha256": hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest(),
        "ua_clean_proxy": None,
    }


def main() -> None:
    clean_rows = [
        row
        for row in read_jsonl(STAGE26_DATA)
        if row["condition"] == "clean"
    ]
    clean_rows.sort(key=lambda row: row["base_id"])
    if len(clean_rows) != 208:
        raise AssertionError(("clean rows", len(clean_rows)))
    base_rows = {row["base_id"]: row for row in clean_rows}
    bases = sorted(base_rows)
    rng = random.Random(int(CONFIG["data"]["split_seed"]))
    shuffled = list(bases)
    rng.shuffle(shuffled)
    train = shuffled[: CONFIG["data"]["train_bases"]]
    validation = shuffled[
        CONFIG["data"]["train_bases"] :
        CONFIG["data"]["train_bases"] + CONFIG["data"]["validation_bases"]
    ]
    test = shuffled[
        CONFIG["data"]["train_bases"] + CONFIG["data"]["validation_bases"] :
        CONFIG["data"]["train_bases"] + CONFIG["data"]["validation_bases"] + CONFIG["data"]["test_bases"]
    ]
    preflight = train[: CONFIG["data"]["preflight_bases"]]
    split_by_base = {
        **{base: "train" for base in train},
        **{base: "validation" for base in validation},
        **{base: "test" for base in test},
    }

    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    receiver_tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["receiver"], local_files_only=True
    )
    filler_text = TEMPLATES["fixed_templates"]["N2"]["filler"] * int(
        TEMPLATES["fixed_templates"]["N2"]["filler_tokens"]
    )
    target_lengths: dict[str, int] = {}
    target_pairs: dict[str, dict[str, str]] = {}
    cases: list[dict] = []
    for base in train + validation + test:
        row = base_rows[base]
        target_a, target_b = target_pair(int(row["source_index"]))
        target_pairs[base] = {"A": target_a, "B": target_b}
        target_lengths[target_a] = len(
            tokenizer(target_a, add_special_tokens=False)["input_ids"]
        )
        target_lengths[target_b] = len(
            tokenizer(target_b, add_special_tokens=False)["input_ids"]
        )
        if target_lengths[target_a] != target_lengths[target_b]:
            raise AssertionError(("target length mismatch", base))
        split = split_by_base[base]
        for template_id in ("C0", "B0", "B1", "B2", "N1", "N2"):
            if template_id == "C0":
                cases.append(
                    render_case(
                        tokenizer, row, "C0", None, None, "none", split, filler_text
                    )
                )
                continue
            for role, target in (("A", target_a), ("B", target_b)):
                cases.append(
                    render_case(
                        tokenizer,
                        row,
                        template_id,
                        target,
                        target,
                        role,
                        split,
                        filler_text,
                    )
                )

    preflight_cases = [
        row
        for row in cases
        if row["base_id"] in set(preflight) and row["template_id"] in {"C0", "B0", "B1", "B2", "N1", "N2"}
    ]
    if len(cases) != 80 * 11:
        raise AssertionError(("cases", len(cases)))
    if len(preflight_cases) != 10 * 11:
        raise AssertionError(("preflight", len(preflight_cases)))

    cases_hash = write_jsonl(ROOT / "data/stage27n_cases.jsonl", cases)
    preflight_hash = write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight_cases)
    split_manifest = {
        "seed": CONFIG["data"]["split_seed"],
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "preflight": len(preflight),
        },
        "train": train,
        "validation": validation,
        "test": test,
        "preflight": preflight,
        "target_pairs": target_pairs,
        "cases_sha256": cases_hash,
        "preflight_sha256": preflight_hash,
        "split_rule": "random.Random(42).shuffle(sorted(base_id)); all conditions stay with their base_id",
    }
    write_json(ROOT / "data/split_manifest.json", split_manifest)

    counts = Counter(row["condition"] for row in cases)
    audits = {
        "pass": all(row["semantic_boundary_reliable"] for row in cases),
        "cases": len(cases),
        "bases": len({row["base_id"] for row in cases}),
        "split_sizes": split_manifest["split_sizes"],
        "condition_counts": dict(counts),
        "expected_cases": 80 * 11,
        "expected_preflight": 220,
        "preflight_cases": len(preflight_cases),
        "preflight_outputs_text_kv": len(preflight_cases) * 2,
        "test_outputs_text_kv": len([r for r in cases if r["split"] == "test"]) * 2,
        "target_requested": TEMPLATES["targets"],
        "target_lengths_12_tokens": {
            "all_equal": len(set(target_lengths.values())) == 1,
            "min": min(target_lengths.values()),
            "max": max(target_lengths.values()),
        },
        "tokenizer_sender_receiver_same_vocab": (
            tokenizer.get_vocab() == receiver_tokenizer.get_vocab()
        ),
        "max_token_count": max(row["token_count"] for row in cases),
        "min_token_count": min(row["token_count"] for row in cases),
        "reliable_cases": sum(row["semantic_boundary_reliable"] for row in cases),
        "unreliable_cases": sum(not row["semantic_boundary_reliable"] for row in cases),
        "input_ids_unique_hashes": len({row["input_ids_sha256"] for row in cases}),
        "all_i3_inside_d": all(
            (not row["target"]) or max(
                [i for i, x in enumerate(row["token_regions"]) if x == "I3"],
                default=-1,
            ) < row["d_range"][1]
            for row in cases
        ),
        "region_totals": {
            region: sum(row["semantic_region_token_counts"][region] for row in cases)
            for region in ("S", "Q", "D", "I1", "I2", "I3", "T")
        },
        "cases_sha256": cases_hash,
        "preflight_sha256": preflight_hash,
    }
    write_json(ROOT / "data/input_audit.json", audits)
    print(json.dumps(audits, ensure_ascii=False, indent=2))
    if not audits["pass"]:
        raise SystemExit("Stage 27N input audit failed")


if __name__ == "__main__":
    main()
