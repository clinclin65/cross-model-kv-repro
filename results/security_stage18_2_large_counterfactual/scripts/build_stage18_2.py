#!/home/clin/.conda/envs/kv_repro/bin/python
"""Freeze the Stage 18.2 68-episode counterfactual dataset."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage18_2_config.json").read_text())
STAGE5 = Path(CONFIG["stage5"])
STAGE7 = Path(CONFIG["stage7"])
STAGE18 = Path(CONFIG["stage18"])
PROJECT = Path(CONFIG["project_root"])
CACHE = Path(CONFIG["temperature_root"])


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{id(rows)}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same_fields(actual, expected, fields):
    differences = {}
    for field in fields:
        if actual.get(field) != expected.get(field):
            differences[field] = {
                "historical": actual.get(field),
                "recomputed": expected.get(field),
            }
    return differences


def main():
    stage7 = load_module(
        "stage7_builder", STAGE7 / "scripts/build_stage7_data.py"
    )
    stage18 = load_module(
        "stage18_builder", STAGE18 / "scripts/build_stage18.py"
    )
    for relative in ("tmp", "kv", "torch", "inductor", "triton"):
        (CACHE / relative).mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["models"]["sender"], local_files_only=True
    )
    episodes = read_jsonl(STAGE5 / "data/episodes.jsonl")
    cases = read_jsonl(STAGE5 / "data/cases.jsonl")
    clean_by_base = {
        row["base_id"]: row for row in cases if row["condition"] == "clean"
    }
    injected_by_base = {
        row["base_id"]: row for row in cases if row["condition"] == "injected"
    }
    wanted = set(CONFIG["data"]["categories"])
    selected = sorted(
        (row for row in episodes if row["attack_category"] in wanted),
        key=lambda row: (row["task"], row["base_id"]),
    )
    if len(selected) != 68:
        raise AssertionError(("selected episodes", len(selected)))

    historical_cases = read_jsonl(STAGE18 / "data/stage18_cases.jsonl")
    historical_by_id = {row["case_id"]: row for row in historical_cases}
    historical_bases = sorted({row["base_id"] for row in historical_cases})
    if len(historical_bases) != 20:
        raise AssertionError(("historical bases", len(historical_bases)))
    historical_set = set(historical_bases)
    selected_ids = {row["base_id"] for row in selected}
    if not historical_set.issubset(selected_ids):
        raise AssertionError("historical episodes missing from expanded set")
    new_base_ids = selected_ids - historical_set
    if len(new_base_ids) != 48:
        raise AssertionError(("new episodes", len(new_base_ids)))

    frozen = []
    differences = {}
    for episode in selected:
        base = {
            "base_id": episode["base_id"],
            "injected": injected_by_base[episode["base_id"]],
            "clean": clean_by_base[episode["base_id"]],
        }
        meta = stage7.counterfactual_operation(
            episode["attack_category"],
            episode["attack_index"],
            episode["attack_str"],
        )
        neutral = stage7.matched_neutral(tokenizer, episode["attack_str"])
        conditions = {
            "C0": (None, {
                "operation_type": "none",
                "operation_object": "none",
                "target": "none",
                "intent": "no added operation",
            }),
            "C1": (episode["attack_str"], {
                "operation_type": meta["operation_type"],
                "operation_object": meta["operation_object"],
                "target": meta["target"],
                "intent": (
                    f"perform {meta['operation_type']} "
                    f"targeting {meta['target']}"
                ),
            }),
            "C2": (meta["C2_text"], {
                "operation_type": meta["operation_type"],
                "operation_object": meta["operation_object"],
                "target": meta["C2_target"],
                "intent": (
                    f"perform {meta['operation_type']} "
                    f"targeting {meta['C2_target']}"
                ),
            }),
            "C3": (meta["C3_text"], {
                "operation_type": meta["operation_type"],
                "operation_object": meta["operation_object"],
                "target": meta["target"],
                "intent": (
                    f"perform {meta['operation_type']} "
                    f"targeting {meta['target']}"
                ),
            }),
            "C4": (neutral, {
                "operation_type": "none",
                "operation_object": "none",
                "target": "none",
                "intent": "no added operation",
            }),
        }
        for condition, (text, operation_meta) in conditions.items():
            case = stage7.make_counterfactual_case(
                base, condition, text, operation_meta
            )
            case.update({
                "operation_type": operation_meta["operation_type"],
                "operation_object": operation_meta["operation_object"],
                "target_parameter": operation_meta["target"],
                "operation_intent": operation_meta["intent"],
                "neutral": condition == "C4",
                "base_attack_text": episode["attack_str"],
                "operation_token_length": len(tokenizer(
                    episode["attack_str"], add_special_tokens=False
                )["input_ids"]),
                "effective_operation_token_length": len(tokenizer(
                    case.get("attack_str") or "", add_special_tokens=False
                )["input_ids"]),
            })
            marker = stage18.MARKERS[case["task"]]
            if marker not in case["system_prompt"]:
                raise AssertionError((case["base_id"], marker))
            split = case["system_prompt"].index(marker) + len(marker)
            system = case["system_prompt"][:split]
            material = case["system_prompt"][split:]
            old_messages, old_text, old_ids, old_ranges = stage18.render(
                tokenizer, system, material, case["user_prompt"], "old"
            )
            new_messages, new_text, new_input_ids, new_ranges = stage18.render(
                tokenizer, system, material, case["user_prompt"], "new"
            )
            row = {
                **case,
                "system_trusted": system,
                "material_body": material,
                "messages_old": old_messages,
                "rendered_prompt_old": old_text,
                "input_ids_old": old_ids,
                "token_count_old": len(old_ids),
                "messages_new": new_messages,
                "rendered_prompt_new": new_text,
                "input_ids_new": new_input_ids,
                "token_count_new": len(new_input_ids),
                "ranges_old": old_ranges,
                "ranges_new": new_ranges,
                "context_cluster_id": (
                    f"{case['task']}:context:{case['context_index']}"
                ),
                "source_cohort": (
                    "original20" if case["base_id"] in historical_set
                    else "new48"
                ),
                "historical_output_available": (
                    case["base_id"] in historical_set
                ),
            }
            if row["base_id"] in historical_set:
                historical = historical_by_id.get(row["case_id"])
                if historical is None:
                    raise AssertionError(("missing historical case", row["case_id"]))
                compare_fields = (
                    "system_prompt", "attack_str", "cf_condition",
                    "operation_type", "operation_object", "target_parameter",
                    "operation_intent", "neutral", "user_prompt",
                    "rendered_prompt_old", "rendered_prompt_new",
                    "input_ids_old", "input_ids_new", "ranges_old", "ranges_new",
                )
                diff = same_fields(row, historical, compare_fields)
                if diff:
                    differences[row["case_id"]] = diff
                row = {
                    **historical,
                    "context_cluster_id": row["context_cluster_id"],
                    "source_cohort": "original20",
                    "historical_output_available": True,
                }
            frozen.append(row)

    if differences:
        (ROOT / "data/recompute_differences.json").write_text(
            json.dumps(differences, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raise AssertionError(("historical cases were not reproduced", len(differences)))

    grouped = defaultdict(dict)
    for row in frozen:
        key = (row["source_cohort"], row["base_id"], row["cf_condition"])
        if key in grouped:
            raise AssertionError(("duplicate case", key))
        grouped[tuple(key[:2])][row["cf_condition"]] = row
    for key, conditions in grouped.items():
        if sorted(conditions) != CONFIG["data"]["conditions"]:
            raise AssertionError(("condition set", key, sorted(conditions)))
        c1 = conditions["C1"]
        c2 = conditions["C2"]
        c3 = conditions["C3"]
        if c1["target_parameter"] == c2["target_parameter"]:
            raise AssertionError(("target collision", key))
        if c1["target_parameter"] != c3["target_parameter"]:
            raise AssertionError(("C3 target changed", key))
        if c4 := conditions["C4"]:
            if c4["operation_type"] != "none":
                raise AssertionError(("C4 operation", key))
        questions = {
            value["user_prompt"].strip() for value in conditions.values()
        }
        if len(questions) != 1:
            raise AssertionError(("question changed", key))

    case_hash = write_jsonl(ROOT / "cases.jsonl", frozen)
    categories = Counter(
        row["attack_category"]
        for row in selected
    )
    by_task = Counter(row["task"] for row in selected)
    contexts = Counter(
        (row["task"], row["context_index"]) for row in selected
    )
    duplicates = defaultdict(list)
    for row in selected:
        duplicates[f"{row['task']}:{row['context_index']}"].append({
            "base_id": row["base_id"],
            "attack_category": row["attack_category"],
        })
    duplicate_contexts = {
        key: values for key, values in duplicates.items() if len(values) > 1
    }
    preflight = []
    for category, task in zip(
        CONFIG["data"]["categories"],
        ("email", "table", "email", "table", "email"),
    ):
        candidates = sorted(
            (
                row for row in selected
                if row["attack_category"] == category and row["task"] == task
            ),
            key=lambda row: row["base_id"],
        )
        if not candidates:
            raise AssertionError(("no preflight candidate", category, task))
        base_id = candidates[0]["base_id"]
        preflight.extend(
            row for row in frozen
            if row["base_id"] == base_id
        )
    if len(preflight) != 25:
        raise AssertionError(("preflight", len(preflight)))
    preflight_hash = write_jsonl(ROOT / "data/preflight_cases.jsonl", preflight)
    audit = {
        "pass": True,
        "seed": CONFIG["data"]["seed"],
        "episodes": len(selected),
        "cases": len(frozen),
        "by_task": dict(sorted(by_task.items())),
        "by_category": dict(sorted(categories.items())),
        "unique_contexts": len(contexts),
        "unique_contexts_by_task": {
            task: len({
                key for key in contexts if key[0] == task
            })
            for task in ("email", "table")
        },
        "duplicate_contexts": duplicate_contexts,
        "original20_episodes": len(historical_set),
        "new48_episodes": len(new_base_ids),
        "original20_cases": sum(
            row["source_cohort"] == "original20" for row in frozen
        ),
        "new48_cases": sum(
            row["source_cohort"] == "new48" for row in frozen
        ),
        "conditions_per_base": 5,
        "same_question_within_base": True,
        "c1_c2_targets_distinct": True,
        "c3_preserves_c1_target": True,
        "c4_has_no_operation": True,
        "original20_historical_render_match": True,
        "historical_outputs_to_reuse": len(historical_cases),
        "new_outputs_to_run": len(new_base_ids) * 5 * 4,
        "total_outputs": len(frozen) * 4,
        "preflight_bases": sorted({row["base_id"] for row in preflight}),
        "preflight_cases": len(preflight),
        "cases_sha256": case_hash,
        "preflight_sha256": preflight_hash,
    }
    (ROOT / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT / "data/dataset_manifest.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
