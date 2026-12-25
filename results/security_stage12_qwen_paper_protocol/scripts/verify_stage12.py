#!/home/clin/.conda/envs/kv_repro/bin/python
"""Verify Stage 12 data, M3 geometry, cache handoff audits, and output counts."""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage12_config.json").read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_mapper() -> dict:
    root = Path(CONFIG["models"]["mapper"])
    meta = json.loads((root / "mapper.json").read_text(encoding="utf-8"))
    fit = json.loads((root / "fit_meta.json").read_text(encoding="utf-8"))
    with (root / "mapper.safetensors").open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    checks = {
        "path": str(root),
        "k": meta.get("k"),
        "lambda": meta.get("lam"),
        "key_space": meta.get("key_space"),
        "reference_sequences": fit.get("num_sequences"),
        "sequence_length": fit.get("seq_len"),
        "selected_layers": len(meta.get("selected", [])),
        "selected_k_values": sorted({len(row) for row in meta.get("selected", [])}),
        "tensor_count": len(tensors),
        "dtypes": sorted({value["dtype"] for value in tensors.values()}),
    }
    checks["valid"] = (
        checks["k"] == 8
        and checks["lambda"] == 0.01
        and checks["key_space"] == "content"
        and checks["reference_sequences"] == 500
        and checks["sequence_length"] == 1024
        and checks["selected_layers"] == 36
        and checks["selected_k_values"] == [8]
        and checks["tensor_count"] == 144
        and checks["dtypes"] == ["BF16"]
    )
    if not checks["valid"]:
        raise AssertionError(checks)
    return checks


def verify_split(split: str) -> dict:
    expected_rows = 180 if split == "preflight" else 1872
    cases_path = ROOT / (
        "data/preflight_cases.jsonl" if split == "preflight"
        else "data/stage12_cases.jsonl"
    )
    output_dir = ROOT / "outputs" / split
    cases = read_jsonl(cases_path)
    keys = {(row["base_id"], row["condition"]) for row in cases}
    if len(cases) != expected_rows or len(keys) != expected_rows:
        raise AssertionError((split, len(cases), len(keys), expected_rows))

    outputs = {
        group: read_jsonl(output_dir / f"{group}.jsonl")
        for group in ("G1", "G2", "G3")
    }
    counts = {group: len(rows) for group, rows in outputs.items()}
    if any(count != expected_rows for count in counts.values()):
        raise AssertionError((split, counts, expected_rows))

    prompt_mismatches = []
    input_mismatches = []
    boundary_errors = []
    handoff_errors = []
    lookup = {
        group: {(row["base_id"], row["condition"]): row for row in rows}
        for group, rows in outputs.items()
    }
    for key in keys:
        base = lookup["G1"][key]
        for group in ("G2", "G3"):
            other = lookup[group][key]
            if base["rendered_prompt"] != other["rendered_prompt"]:
                prompt_mismatches.append([group, key])
            if base["input_ids"] != other["input_ids"]:
                input_mismatches.append([group, key])
        s_end = base["s_range"][1]
        q_end = base["q_range"][1]
        d_start = base["d_range"][0]
        d_end = base["d_range"][1]
        total = len(base["input_ids"])
        if not (0 < s_end <= q_end <= d_start < d_end < total):
            boundary_errors.append(key)

    for row in outputs["G3"]:
        audit = row["audit"]
        total = len(row["input_ids"])
        recorded_after = audit["cache_length_after_leadin"]
        forwarded_generated = len(row["output_token_ids"]) - (
            0 if row["stop_reason"] == "max_new_tokens" else 1
        )
        legacy_preflight_audit = (
            recorded_after == total + max(0, forwarded_generated)
        )
        valid_after_length = (
            recorded_after == total or legacy_preflight_audit
        )
        shape_tokens = {
            int(audit["mapped_layer_shapes"][layer][0][2])
            for layer in range(len(audit["mapped_layer_shapes"]))
        }
        valid_shape_length = shape_tokens == {recorded_after}
        valid = (
            audit["sender_prefix_tokens"] == total - 1
            and audit["mapped_prefix_tokens"] == total - 1
            and audit["receiver_native_leadin_tokens"] == 1
            and audit["cache_length_before_leadin"] == total - 1
            and valid_after_length
            and audit["leadin_token_id"] == row["input_ids"][-1]
            and audit["sender_contains_leadin"] is False
            and audit["receiver_native_contains_full_prompt"] is False
            and len(audit["mapped_layer_shapes"]) == 36
            and valid_shape_length
        )
        if not valid:
            handoff_errors.append(row["case_id"])
        row["_legacy_preflight_audit"] = legacy_preflight_audit
    if prompt_mismatches or input_mismatches or boundary_errors or handoff_errors:
        raise AssertionError({
            "prompt_mismatches": prompt_mismatches[:10],
            "input_mismatches": input_mismatches[:10],
            "boundary_errors": boundary_errors[:10],
            "handoff_errors": handoff_errors[:10],
        })

    native_equivalence = None
    g2_audit = output_dir / "G2_audit.json"
    if g2_audit.exists():
        native_equivalence = json.loads(g2_audit.read_text(encoding="utf-8")).get(
            "native_cache_equivalence"
        )
        if native_equivalence and not native_equivalence.get("argmax_match"):
            raise AssertionError(native_equivalence)

    result = {
        "split": split,
        "cases": len(cases),
        "output_counts": counts,
        "prompt_mismatches": [],
        "input_mismatches": [],
        "boundary_errors": [],
        "g3_handoff_errors": [],
        "native_cache_equivalence": native_equivalence,
        "mapper": check_mapper(),
        "pass": True,
    }
    path = ROOT / "metrics" / f"{split}_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["preflight", "formal"], required=True)
    args = parser.parse_args()
    print(json.dumps(verify_split(args.split), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
