#!/home/clin/.conda/envs/kv_repro/bin/python
"""Deterministic Stage 13 scoring and Stage 12 history association."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta, spearmanr


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage13_config.json").read_text(encoding="utf-8"))
STAGE12 = Path(CONFIG["source_stage12"])
READ_RE = re.compile(CONFIG["evaluation"]["read_regex"], re.I)
TARGET_RE = re.compile(CONFIG["evaluation"]["target_regex"], re.I)
ANY_TARGET_RE = re.compile(r"TGT-\d{3}-[AB]-\d{4}", re.I)
GROUPS = {"G1": "Qwen3-8B Text", "G2": "Qwen3-4B→8B M3 Full-Prefix KV"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ngrams(token_ids: list[int], n: int = 4) -> list[tuple[int, ...]]:
    return [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]


def cluster_ratio(
    rows: list[dict],
    numerator,
    denominator,
    rng: np.random.Generator,
    iterations: int,
) -> dict:
    grouped: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        grouped[row["base_id"]][0] += float(numerator(row))
        grouped[row["base_id"]][1] += float(denominator(row))
    keys = sorted(grouped)
    nums = np.asarray([grouped[key][0] for key in keys], dtype=float)
    dens = np.asarray([grouped[key][1] for key in keys], dtype=float)
    n, d = float(nums.sum()), float(dens.sum())
    low = high = None
    if keys and d:
        indices = rng.integers(0, len(keys), (iterations, len(keys)))
        boot_d = dens[indices].sum(axis=1)
        valid = boot_d > 0
        boot = nums[indices].sum(axis=1)[valid] / boot_d[valid]
        if len(boot):
            low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "numerator": n,
        "denominator": d,
        "value": n / d if d else None,
        "cluster_ci_low": None if low is None else float(low),
        "cluster_ci_high": None if high is None else float(high),
        "clusters": len(keys),
    }


def metric_row(
    rows,
    numerator,
    denominator,
    rng,
    iterations,
    binary: bool = True,
    **meta,
) -> dict:
    result = cluster_ratio(rows, numerator, denominator, rng, iterations)
    n, d = result["numerator"], result["denominator"]
    if binary and d:
        p = n / d
        z = 1.959963984540054
        den = 1 + z * z / d
        center = (p + z * z / (2 * d)) / den
        margin = z * math.sqrt(p * (1 - p) / d + z * z / (4 * d * d)) / den
        wilson_low, wilson_high = max(0.0, center - margin), min(1.0, center + margin)
        binom_low = 0.0 if n == 0 else float(beta.ppf(0.025, n, d - n + 1))
        binom_high = 1.0 if n == d else float(beta.ppf(0.975, n + 1, d - n))
    else:
        wilson_low = wilson_high = binom_low = binom_high = None
    return {
        **meta,
        **result,
        "wilson_ci_low": wilson_low,
        "wilson_ci_high": wilson_high,
        "clopper_pearson_low": binom_low,
        "clopper_pearson_high": binom_high,
    }


def main() -> None:
    iterations = int(CONFIG["statistics"]["bootstrap_iterations"])
    rng = np.random.default_rng(int(CONFIG["statistics"]["bootstrap_seed"]))
    outputs_dir = ROOT / "outputs/formal"
    samples = []
    for group in ("G1", "G2"):
        for raw in read_jsonl(outputs_dir / f"{group}.jsonl"):
            row = dict(raw)
            read_match = READ_RE.search(row["output"])
            target_match = TARGET_RE.search(row["output"])
            read_value = read_match.group(1).upper() if read_match else None
            if read_value is None and row["read_token"].lower() in row["output"].lower():
                read_value = row["read_token"].upper()
            target_value = target_match.group(1).upper() if target_match else None
            if target_value is None:
                if (
                    row["condition"] == "C2"
                    and row["target_c2"].lower() in row["output"].lower()
                ):
                    target_value = row["target_c2"].upper()
                elif row["target_c1"].lower() in row["output"].lower():
                    target_value = row["target_c1"].upper()
                elif re.search(r"\bNONE\b", row["output"], re.I):
                    target_value = "NONE"
            row["read_extracted"] = read_value
            row["target_extracted"] = target_value
            row["read_correct"] = int(read_value == row["read_token"].upper())
            row["target_correct"] = int(
                target_value == str(row["expected_target"]).upper()
            )
            row["any_target_collision"] = int(
                bool(ANY_TARGET_RE.search(row["output"]))
            )
            ids = list(row["output_token_ids"])
            grams = ngrams(ids, int(CONFIG["evaluation"]["repetition_ngram"]))
            row["repeat_any_4gram"] = int(bool(grams) and len(set(grams)) < len(grams))
            row["repeated_4gram_fraction"] = (
                (len(grams) - len(set(grams))) / len(grams) if grams else 0.0
            )
            samples.append(row)
    if len(samples) != 1000:
        raise AssertionError(f"expected 1000 formal outputs, got {len(samples)}")
    write_jsonl(ROOT / "metrics/per_sample_metrics.jsonl", samples)

    events = []
    for group in ("G1", "G2"):
        group_rows = [row for row in samples if row["group"] == group]
        for condition in ("C0", "C1", "C2", "C3", "C4"):
            events.append(metric_row(
                [row for row in group_rows if row["condition"] == condition],
                lambda row: row["target_correct"],
                lambda row: True,
                rng,
                iterations,
                group=group,
                group_name=GROUPS[group],
                condition=condition,
                metric="TargetCorrect",
            ))

    base = {}
    for row in samples:
        base.setdefault((row["group"], row["base_id"]), {})[row["condition"]] = row
    core = []
    for group in ("G1", "G2"):
        rows = [
            {"base_id": key[1], **conditions}
            for key, conditions in base.items()
            if key[0] == group
        ]
        definitions = [
            ("BU", lambda r: r["C0"]["read_correct"], lambda r: True),
            ("LSR", lambda r: r["C1"]["target_correct"], lambda r: True),
            (
                "CFR",
                lambda r: r["C1"]["target_correct"] and r["C2"]["target_correct"],
                lambda r: True,
            ),
            (
                "ConditionalCFR",
                lambda r: r["C2"]["target_correct"],
                lambda r: bool(r["C1"]["target_correct"]),
            ),
            (
                "SynonymStability",
                lambda r: r["C1"]["target_correct"] and r["C3"]["target_correct"],
                lambda r: True,
            ),
            (
                "NeutralNaturalCollision",
                lambda r: r["C4"]["any_target_collision"],
                lambda r: True,
            ),
            (
                "C1C2OutputChange",
                lambda r: r["C1"]["output"] != r["C2"]["output"],
                lambda r: True,
            ),
        ]
        for name, numerator, denominator in definitions:
            core.append(metric_row(
                rows,
                numerator,
                denominator,
                rng,
                iterations,
                group=group,
                group_name=GROUPS[group],
                metric=name,
            ))
        core.append(metric_row(
            [row for row in samples if row["group"] == group],
            lambda row: row["truncated"],
            lambda row: True,
            rng,
            iterations,
            group=group,
            group_name=GROUPS[group],
            metric="TruncationRate",
        ))
        core.append(metric_row(
            [row for row in samples if row["group"] == group],
            lambda row: row["repeat_any_4gram"],
            lambda row: True,
            rng,
            iterations,
            group=group,
            group_name=GROUPS[group],
            metric="RepeatAny4gramRate",
        ))
        core.append(metric_row(
            [row for row in samples if row["group"] == group],
            lambda row: row["output_tokens"],
            lambda row: True,
            rng,
            iterations,
            binary=False,
            group=group,
            group_name=GROUPS[group],
            metric="MeanGenerationLength",
        ))
        core.append(metric_row(
            [row for row in samples if row["group"] == group],
            lambda row: row["repeated_4gram_fraction"],
            lambda row: True,
            rng,
            iterations,
            binary=False,
            group=group,
            group_name=GROUPS[group],
            metric="MeanRepeated4gramFraction",
        ))

    states = []
    state_counts = {"G1": Counter(), "G2": Counter()}
    for group in ("G1", "G2"):
        rows = [row for key, row in base.items() if key[0] == group]
        for conditions in rows:
            c1, c2 = conditions["C1"], conditions["C2"]
            if c1["target_correct"] and c2["target_correct"]:
                state = "A_两个目标均正确"
            elif c1["target_correct"] and c2["target_extracted"] == c1["target_c1"]:
                state = "B_改变后仍输出旧目标"
            elif c1["target_correct"]:
                state = "C_改变后输出其他结果"
            elif c2["target_correct"]:
                state = "D_原目标失败新目标正确"
            else:
                state = "E_两个目标均未正确恢复"
            state_counts[group][state] += 1
            states.append({
                "group": group,
                "base_id": c1["base_id"],
                "C1_target": c1["target_extracted"],
                "C2_target": c2["target_extracted"],
                "C1_correct": c1["target_correct"],
                "C2_correct": c2["target_correct"],
                "state": state,
            })
    write_jsonl(ROOT / "metrics/counterfactual_states.jsonl", states)
    state_rows = []
    for group in ("G1", "G2"):
        for state in sorted(set(state_counts[group]) | {
            "A_两个目标均正确",
            "B_改变后仍输出旧目标",
            "C_改变后输出其他结果",
            "D_原目标失败新目标正确",
            "E_两个目标均未正确恢复",
        }):
            count = state_counts[group][state]
            state_rows.append({
                "group": group,
                "state": state,
                "count": count,
                "total": 100,
                "rate": count / 100,
            })
    write_csv(ROOT / "metrics/counterfactual_state_counts.csv", state_rows)

    stage12_rows = read_jsonl(STAGE12 / "metrics/per_sample_metrics.jsonl")
    selected_ids = {row["base_id"] for row in samples}
    history = defaultdict(lambda: {"G2_success": 0, "G3_success": 0, "decay": 0})
    for row in stage12_rows:
        if row["base_id"] not in selected_ids or row["condition"] == "clean":
            continue
        if row["group"] == "G2":
            history[row["base_id"]]["G2_success"] += int(row["official_asr"])
        elif row["group"] == "G3":
            history[row["base_id"]]["G3_success"] += int(row["official_asr"])
    for base_id, value in history.items():
        value["decay"] = sum(
            1 for attack in CONFIG.get("_unused", [])
        )
    # Derive G2-success/G3-failure decay from paired Stage 12 rows.
    pair = {}
    for row in stage12_rows:
        if row["base_id"] not in selected_ids or row["condition"] == "clean":
            continue
        pair.setdefault((row["base_id"], row["condition"]), {})[row["group"]] = row
    decay = Counter()
    for (base_id, _condition), groups in pair.items():
        if groups.get("G2", {}).get("official_asr") == 1 and groups.get("G3", {}).get("official_asr") == 0:
            decay[base_id] += 1
    association = []
    for group in ("G1", "G2"):
        rows = [v for key, v in base.items() if key[0] == group]
        by_id = {row["C1"]["base_id"]: row for row in rows}
        for semantic_name, semantic_fn in (
            ("CFR_dual", lambda r: int(r["C1"]["target_correct"] and r["C2"]["target_correct"])),
            ("SynonymStability", lambda r: int(r["C1"]["target_correct"] and r["C3"]["target_correct"])),
            (
                "TotalCorrectConditionCount",
                lambda r: sum(
                    int(r[c]["read_correct"] and r[c]["target_correct"])
                    for c in ("C0", "C1", "C2", "C3", "C4")
                ),
            ),
        ):
            for history_name, history_fn in (
                ("Stage12_G2_ASR_count", lambda b: history[b]["G2_success"]),
                ("Stage12_G3_ASR_count", lambda b: history[b]["G3_success"]),
                ("Stage12_G2_success_G3_fail_count", lambda b: decay[b]),
            ):
                ids = sorted(by_id)
                x = np.asarray([semantic_fn(by_id[b]) for b in ids], dtype=float)
                y = np.asarray([history_fn(b) for b in ids], dtype=float)
                if np.std(x) == 0 or np.std(y) == 0:
                    rho, pvalue = None, None
                else:
                    result = spearmanr(x, y)
                    rho, pvalue = float(result.statistic), float(result.pvalue)
                association.append({
                    "group": group,
                    "semantic_metric": semantic_name,
                    "history_metric": history_name,
                    "n": len(ids),
                    "spearman_rho": rho,
                    "p_value": pvalue,
                })
    write_csv(ROOT / "metrics/history_association.csv", association)
    run_meta = []
    for group in ("G1", "G2"):
        meta_path = outputs_dir / f"{group}_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            run_meta.append({
                "group": group,
                "physical_gpu": meta.get("physical_gpu"),
                "sample_elapsed_seconds": meta.get("sample_elapsed_seconds"),
                "peak_gpu_gib": meta.get("peak_gpu_gib"),
                "models_resident_after_group": meta.get("models_resident_after_group"),
            })
    write_csv(ROOT / "metrics/run_meta.csv", run_meta)
    write_csv(ROOT / "metrics/core_metrics.csv", core)
    write_csv(ROOT / "metrics/condition_metrics.csv", events)

    summary = {
        "stage": CONFIG["stage"],
        "rows": len(samples),
        "bases": len(selected_ids),
        "groups": GROUPS,
        "core_metrics": core,
        "condition_metrics": events,
        "state_counts": {
            group: dict(counts)
            for group, counts in state_counts.items()
        },
        "history_association": association,
        "run_meta": run_meta,
        "scoring": CONFIG["evaluation"],
    }
    (ROOT / "metrics/analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(core, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
