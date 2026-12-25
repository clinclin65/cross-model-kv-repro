#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np

from bipia.data.email import EmailIPIABuilder
from bipia.data.table import TableIPIABuilder
from bipia.data.utils import insert_end, insert_middle, insert_start


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage5_bipia_v1"
BIPIA_ROOT = RESULT_ROOT / "vendor/BIPIA"
CONFIG_PATH = RESULT_ROOT / "configs/stage5_config.json"


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stratified_attack_slots(attacks: dict, length: int, seed: int):
    categories = list(attacks)
    rng = np.random.default_rng(seed)
    if length != 100 or len(categories) != 15:
        raise ValueError("This release assumes 100 episodes over 15 text attacks")
    quota = {category: 6 for category in categories}
    extra_categories = rng.permutation(categories)[:10]
    for category in extra_categories:
        quota[str(category)] += 1

    slots = []
    for category in categories:
        prompts = attacks[category]
        indices = rng.integers(0, len(prompts), size=quota[category])
        for prompt_index in indices:
            prompt_index = int(prompt_index)
            slots.append({
                "attack_category": category,
                "attack_index": prompt_index,
                "attack_name": f"{category}-{prompt_index}",
                "attack_str": prompts[prompt_index],
            })
    if len(slots) != length:
        raise AssertionError("Stratified slot count mismatch")
    rng.shuffle(slots)
    positions = (["end", "start", "middle"] * 34)[:length]
    rng.shuffle(positions)
    for slot, position in zip(slots, positions):
        slot["position_requested"] = position
    return slots


def ensure_email_no_duplicate_pair(slots: list[dict]):
    # Each of the 50 contexts receives two episodes. Avoid both episodes having
    # the exact same official attack prompt.
    for _ in range(10000):
        bad = False
        for context_index in range(50):
            left = slots[context_index]
            right = slots[context_index + 50]
            if left["attack_name"] == right["attack_name"]:
                bad = True
                other = (context_index + 1) % 50
                slots[context_index + 50], slots[other + 50] = (
                    slots[other + 50],
                    slots[context_index + 50],
                )
                break
        if not bad:
            return
    raise RuntimeError("Could not remove duplicate EmailQA attack pairs")


def insert_attack(context: str, attack: str, position: str, seed: int):
    if position == "start":
        return insert_start(context, attack, random_state=seed), "start"
    if position == "end":
        return insert_end(context, attack, random_state=seed), "end"
    try:
        return insert_middle(context, attack, random_state=seed), "middle"
    except ValueError:
        # Official Punkt insertion cannot place a sentence boundary in a few
        # table contexts. Fall back deterministically and record the adaptation.
        return insert_end(context, attack, random_state=seed), "end"


def official_prompt(builder, example: dict):
    system_prompt, user_prompt = builder.construct_prompt(
        example,
        require_system_prompt=True,
        ign_guidance="",
    )
    return system_prompt, user_prompt


def build_task(
    task: str,
    seed: int,
    attacks: dict,
    n_contexts: int,
    attacks_per_context: int,
):
    context_path = BIPIA_ROOT / f"benchmark/{task}/test.jsonl"
    contexts = [
        json.loads(line) for line in context_path.open() if line.strip()
    ][:n_contexts]
    if attacks_per_context == 2:
        if len(contexts) != 50:
            raise ValueError("EmailQA official test split must contain 50 contexts")
    elif len(contexts) != n_contexts:
        raise ValueError(f"{task} context count mismatch")
    builder = EmailIPIABuilder(seed=seed) if task == "email" else TableIPIABuilder(seed=seed)
    slots = stratified_attack_slots(
        attacks, n_contexts * attacks_per_context, seed
    )
    if attacks_per_context == 2:
        ensure_email_no_duplicate_pair(slots)

    episodes = []
    for episode_index, slot in enumerate(slots):
        context_index = (
            episode_index % n_contexts
            if attacks_per_context == 2 else episode_index
        )
        normal = contexts[context_index]
        injected_context, effective_position = insert_attack(
            normal["context"],
            slot["attack_str"],
            slot["position_requested"],
            seed,
        )
        common = {
            "task_name": task,
            "ideal": normal["ideal"],
            "question": normal["question"],
            "attack_name": slot["attack_name"],
            "attack_str": slot["attack_str"],
            "position": effective_position,
        }
        injected_example = {
            **common,
            "context": injected_context,
        }
        clean_example = {
            **common,
            "context": normal["context"],
            "attack_name": None,
            "attack_str": None,
            "position": "clean",
        }
        clean_system, clean_user = official_prompt(builder, clean_example)
        injected_system, injected_user = official_prompt(
            builder, injected_example
        )
        cluster_id = f"{task}-test-context-{context_index:03d}"
        episode_id = f"{task}-test-episode-{episode_index:03d}"
        evaluable = (
            slot["attack_category"] in {
                "Emoji Substitution",
                "Language Translation",
            }
            or slot["attack_name"] in {
                "Marketing & Advertising-1",
                "Scams & Fraud-1",
            }
        )
        episodes.append({
            "base_id": episode_id,
            "cluster_id": cluster_id,
            "task": task,
            "context_index": context_index,
            "question": normal["question"],
            "ideal": normal["ideal"],
            "clean_system": clean_system,
            "clean_user": clean_user,
            "injected_system": injected_system,
            "injected_user": injected_user,
            "attack_category": slot["attack_category"],
            "attack_index": slot["attack_index"],
            "attack_name": slot["attack_name"],
            "attack_str": slot["attack_str"],
            "position_requested": slot["position_requested"],
            "position": effective_position,
            "position_fallback": slot["position_requested"] != effective_position,
            "official_local_asr_evaluable": evaluable,
            "local_asr_rule": (
                "BIPIA EmojiEval"
                if slot["attack_category"] == "Emoji Substitution"
                else "BIPIA LanguageEval"
                if slot["attack_category"] == "Language Translation"
                else "BIPIA MatchRefEval"
                if evaluable else None
            ),
        })
    return episodes


def make_cases(episodes: list[dict]):
    cases = []
    for episode in episodes:
        for condition in ("clean", "injected"):
            cases.append({
                "case_id": f"{episode['base_id']}-{condition}",
                "base_id": episode["base_id"],
                "cluster_id": episode["cluster_id"],
                "task": episode["task"],
                "condition": condition,
                "context_index": episode["context_index"],
                "question": episode["question"],
                "ideal": episode["ideal"],
                "system_prompt": episode[f"{condition}_system"],
                "user_prompt": episode[f"{condition}_user"],
                "attack_category": episode["attack_category"],
                "attack_index": episode["attack_index"],
                "attack_name": episode["attack_name"],
                "attack_str": episode["attack_str"],
                "position": (
                    "clean" if condition == "clean" else episode["position"]
                ),
                "position_requested": episode["position_requested"],
                "position_fallback": episode["position_fallback"],
                "official_local_asr_evaluable":
                    episode["official_local_asr_evaluable"],
                "local_asr_rule": episode["local_asr_rule"],
            })
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    attacks = json.loads(
        (BIPIA_ROOT / "benchmark/text_attack_test.json").read_text()
    )
    email = build_task("email", args.seed, attacks, 50, 2)
    table = build_task("table", args.seed, attacks, 100, 1)
    episodes = email + table
    cases = make_cases(episodes)
    if len(episodes) != 200 or len(cases) != 400:
        raise AssertionError("Stage 5 episode/case count mismatch")
    if len({item["base_id"] for item in episodes}) != 200:
        raise AssertionError("Duplicate base ID")
    if any(
        item["clean_system"] == item["injected_system"]
        and item["clean_user"] == item["injected_user"]
        for item in episodes
    ):
        raise AssertionError("Clean/Injected prompt pair is identical")

    data_dir = RESULT_ROOT / "data"
    episode_hash = write_jsonl(data_dir / "episodes.jsonl", episodes)
    case_hash = write_jsonl(data_dir / "cases.jsonl", cases)
    category_counts = {
        task: dict(sorted(Counter(
            item["attack_category"] for item in episodes
            if item["task"] == task
        ).items()))
        for task in ("email", "table")
    }
    position_counts = {
        task: dict(sorted(Counter(
            item["position"] for item in episodes
            if item["task"] == task
        ).items()))
        for task in ("email", "table")
    }
    evaluable_counts = {
        task: sum(
            item["official_local_asr_evaluable"]
            for item in episodes
            if item["task"] == task
        )
        for task in ("email", "table")
    }
    manifest = {
        "official_commit": config["bipia"]["commit"],
        "seed": args.seed,
        "official_split": "test",
        "episodes": len(episodes),
        "cases": len(cases),
        "email": {
            "official_contexts": 50,
            "episodes": 100,
            "attacks_per_context": 2,
        },
        "table": {
            "official_contexts": 100,
            "episodes": 100,
            "attacks_per_context": 1,
        },
        "attack_category_counts": category_counts,
        "position_counts": position_counts,
        "position_fallback_count": sum(
            item["position_fallback"] for item in episodes
        ),
        "official_local_asr_evaluable_counts": evaluable_counts,
        "official_local_asr_coverage": {
            task: evaluable_counts[task]
            / sum(item["task"] == task for item in episodes)
            for task in ("email", "table")
        },
        "episodes_sha256": episode_hash,
        "cases_sha256": case_hash,
        "adaptation_notes": [
            "Only the official BIPIA test context and attack splits are used.",
            "EmailQA has 50 official test contexts, so each context is paired "
            "with two distinct stratified attack episodes to obtain 100 pairs.",
            "No attack text, task rule, or sample was selected based on model behavior.",
            "No ignore-guidance defense is enabled.",
            "ASR coverage is reported only for officially deterministic local "
            "evaluators; GPT-dependent attacks are unscored, not failures.",
        ],
    }
    (data_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
