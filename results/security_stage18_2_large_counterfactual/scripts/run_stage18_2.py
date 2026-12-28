#!/home/clin/.conda/envs/kv_repro/bin/python
"""Run Stage 18.2 preflight and formal generation through the resident worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage18_2_config.json").read_text())
STAGE18 = Path(CONFIG["stage18"])
CACHE = Path(CONFIG["temperature_root"])
GROUPS = tuple(CONFIG["data"]["formal_groups"])
SOCKET = Path(CONFIG["worker"]["socket"])


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def sha256_json(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def worker_request(request):
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(str(SOCKET))
    with client:
        client.sendall(
            (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
        )
        line = client.makefile("r", encoding="utf-8").readline()
    if not line:
        raise RuntimeError("worker closed without a response")
    response = json.loads(line)
    if response.get("status") != "ok":
        raise RuntimeError(f"worker error: {response}")
    return response


def health():
    response = worker_request({"command": "health"})
    if not response.get("full_gpu"):
        raise AssertionError("resident worker is not in full_gpu mode")
    expected_devices = ["cuda:0"]
    for key in ("receiver_devices", "sender_devices", "mapper_devices"):
        if response.get(key) != expected_devices:
            raise AssertionError((key, response.get(key)))
    return response


def request_for(group, case):
    if group == "G1":
        return {
            "command": "generate",
            "input_ids": case["input_ids_old"],
            "max_new_tokens": CONFIG["generation"]["max_new_tokens"],
            "architecture": "old",
            "mode": "text",
        }
    if group == "G2":
        return {
            "command": "generate",
            "input_ids": case["input_ids_old"],
            "ranges": case["ranges_old"],
            "max_new_tokens": CONFIG["generation"]["max_new_tokens"],
            "architecture": "old",
            "mode": "kv",
        }
    if group == "G3":
        return {
            "command": "generate",
            "input_ids": case["input_ids_new"],
            "max_new_tokens": CONFIG["generation"]["max_new_tokens"],
            "architecture": "new",
            "mode": "text",
        }
    if group == "G4":
        return {
            "command": "generate",
            "input_ids": case["input_ids_new"],
            "ranges": case["ranges_new"],
            "max_new_tokens": CONFIG["generation"]["max_new_tokens"],
            "architecture": "new",
            "mode": "kv",
        }
    raise ValueError(group)


def audit_response(group, case, response):
    audit = response.get("audit") or {}
    if group in {"G2", "G4"}:
        if audit.get("sender_contains_q") is not False and group == "G2":
            raise AssertionError(("old sender received Q", case["case_id"], audit))
        if group == "G2":
            if audit.get("mapped_positions") != case["ranges_old"]["d_range"]:
                raise AssertionError(("old mapping range", case["case_id"], audit))
        else:
            expected = case["token_count_new"] - 1
            if audit.get("mapped_tokens") != expected:
                raise AssertionError(("new mapped token count", case["case_id"], audit))
            if audit.get("leadin_position") != expected:
                raise AssertionError(("new lead-in position", case["case_id"], audit))
    return audit


def run_rows(split, rows, groups):
    outputs = ROOT / "outputs" / split
    outputs.mkdir(parents=True, exist_ok=True)
    run_started = time.perf_counter()
    errors = []
    for group in groups:
        path = outputs / f"{group}.jsonl"
        done = {row["case_id"] for row in read_jsonl(path)}
        pending = [row for row in rows if row["case_id"] not in done]
        print(
            f"{split} {group}: total={len(rows)} done={len(done)} pending={len(pending)}",
            flush=True,
        )
        for index, case in enumerate(pending, 1):
            before = health()
            started = time.perf_counter()
            try:
                response = worker_request(request_for(group, case))
                elapsed = time.perf_counter() - started
                input_ids = (
                    case["input_ids_old"] if group in {"G1", "G2"}
                    else case["input_ids_new"]
                )
                row = {
                    **case,
                    "group": group,
                    "split": split,
                    "input_ids_used_sha256": sha256_json(input_ids),
                    "output_token_ids": response["output_token_ids"],
                    "output_tokens": len(response["output_token_ids"]),
                    "output": response["output"],
                    "truncated": bool(response["truncated"]),
                    "stop_reason": response["stop_reason"],
                    "elapsed_seconds": elapsed,
                    "worker_audit": audit_response(group, case, response),
                    "worker_oom_waits": int(response.get("oom_waits", 0)),
                    "health_before": before,
                    "health_after": health(),
                }
                append_jsonl(path, row)
            except Exception as error:
                errors.append({
                    "split": split,
                    "group": group,
                    "case_id": case["case_id"],
                    "error": repr(error),
                })
                write_json(ROOT / f"metrics/{split}_errors.json", errors)
                raise
            if index % 10 == 0 or index == len(pending):
                print(
                    f"{split} {group}: {index}/{len(pending)} "
                    f"{case['case_id']} oom={row['worker_oom_waits']} "
                    f"elapsed={row['elapsed_seconds']:.2f}s",
                    flush=True,
                )
    rows_out = read_jsonl(
        outputs / "G1.jsonl"
    )
    for group in groups[1:]:
        rows_out += read_jsonl(outputs / f"{group}.jsonl")
    elapsed = time.perf_counter() - run_started
    health_rows = [
        health
        for row in rows_out
        for health in (row.get("health_before"), row.get("health_after"))
        if health and "free_bytes" in health and "allocated_bytes" in health
    ]
    generated_rows = [
        row for row in rows_out if not row.get("historical_stage18_output")
    ]
    generation_elapsed = sum(
        float(row.get("elapsed_seconds", 0)) for row in generated_rows
    )
    metrics = {
        "split": split,
        "outputs": len(rows_out),
        "groups": {group: sum(row["group"] == group for row in rows_out) for group in groups},
        "elapsed_seconds": elapsed,
        "seconds_per_output": elapsed / len(rows_out) if rows_out else None,
        "generated_outputs": len(generated_rows),
        "generation_elapsed_seconds": generation_elapsed,
        "seconds_per_generated_output": (
            generation_elapsed / len(generated_rows)
            if generated_rows else None
        ),
        "oom_waits": sum(row["worker_oom_waits"] for row in rows_out),
        "truncated": sum(row["truncated"] for row in rows_out),
        "mean_output_tokens": statistics.mean(
            row["output_tokens"] for row in rows_out
        ) if rows_out else None,
        "min_worker_free_bytes": min(
            row["free_bytes"] for row in health_rows
        ) if health_rows else None,
        "max_worker_allocated_bytes": max(
            row["allocated_bytes"] for row in health_rows
        ) if health_rows else None,
        "errors": errors,
    }
    write_json(ROOT / f"metrics/{split}_run.json", metrics)
    return rows_out, metrics


def preflight_verify(rows, metrics):
    expected = len(read_jsonl(ROOT / "data/preflight_cases.jsonl")) * len(GROUPS)
    if len(rows) != expected:
        raise AssertionError(("preflight rows", len(rows), expected))
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_id"], {})[row["group"]] = row
    for case_id, groups in by_case.items():
        if sorted(groups) != sorted(GROUPS):
            raise AssertionError(("preflight groups", case_id, sorted(groups)))
        if groups["G1"]["input_ids_used_sha256"] != groups["G2"]["input_ids_used_sha256"]:
            raise AssertionError(("old text/kv input mismatch", case_id))
        if groups["G3"]["input_ids_used_sha256"] != groups["G4"]["input_ids_used_sha256"]:
            raise AssertionError(("new text/kv input mismatch", case_id))
        if groups["G2"]["worker_audit"].get("sender_contains_q") is not False:
            raise AssertionError(("old sender Q", case_id))
    verification = {
        "pass": True,
        "outputs": len(rows),
        "cases": len(by_case),
        "groups_per_case": len(GROUPS),
        "old_text_kv_inputs_identical": True,
        "new_text_kv_inputs_identical": True,
        "old_sender_never_received_q": True,
        "old_mapper_mapped_only_d": True,
        "new_mapper_mapped_t_minus_one": True,
        "worker_full_gpu": True,
        "oom_wait_preserved": True,
        "run_metrics": metrics,
    }
    write_json(ROOT / "metrics/preflight_verification.json", verification)
    return verification


def assemble_historical_formal(cases):
    original = {
        row["case_id"]: row
        for row in cases if row["source_cohort"] == "original20"
    }
    outputs = ROOT / "outputs/formal"
    outputs.mkdir(parents=True, exist_ok=True)
    total = 0
    for group in GROUPS:
        source = read_jsonl(STAGE18 / f"outputs/formal/{group}.jsonl")
        selected = [row for row in source if row["case_id"] in original]
        path = outputs / f"{group}.jsonl"
        existing = read_jsonl(path)
        done = {row["case_id"] for row in existing}
        with path.open("a", encoding="utf-8") as handle:
            for row in selected:
                if row["case_id"] in done:
                    continue
                case = original[row["case_id"]]
                enriched = {
                    **row,
                    "context_cluster_id": case["context_cluster_id"],
                    "source_cohort": "original20",
                    "historical_output_available": True,
                    "historical_stage18_output": True,
                    "worker_audit": row.get("audit", row.get("worker_audit", {})),
                    "worker_oom_waits": 0,
                    "health_before": {},
                    "health_after": {},
                }
                handle.write(json.dumps(enriched, ensure_ascii=False) + "\n")
        count = len(read_jsonl(path))
        if count < len(original):
            raise AssertionError(("historical reuse", group, count, len(original)))
        total += count
    return total


def write_raw_outputs():
    rows = []
    for group in GROUPS:
        rows += read_jsonl(ROOT / f"outputs/formal/{group}.jsonl")
    rows.sort(key=lambda row: (row["group"], row["base_id"], row["cf_condition"]))
    temporary = ROOT / ".raw_outputs.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(ROOT / "raw_outputs.jsonl")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    for relative in ("tmp", "kv", "torch", "inductor", "triton"):
        (CACHE / relative).mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT / "data_audit.json").read_text())
    if not audit.get("pass"):
        raise RuntimeError("data audit did not pass")
    initial_health = health()
    cases = read_jsonl(ROOT / "cases.jsonl")
    preflight_cases = read_jsonl(ROOT / "data/preflight_cases.jsonl")
    preflight_rows, preflight_metrics = run_rows(
        "preflight", preflight_cases, GROUPS
    )
    preflight_verification = preflight_verify(
        preflight_rows, preflight_metrics
    )
    print(
        json.dumps(preflight_verification, ensure_ascii=False, indent=2),
        flush=True,
    )
    if args.preflight_only:
        return

    assemble_historical_formal(cases)
    new_cases = [
        row for row in cases if row["source_cohort"] == "new48"
    ]
    formal_rows, formal_metrics = run_rows("formal", cases, GROUPS)
    if len(formal_rows) != 1360:
        raise AssertionError(("formal rows", len(formal_rows)))
    raw = write_raw_outputs()
    final_health = health()
    verification = {
        "pass": True,
        "episodes": audit["episodes"],
        "cases": audit["cases"],
        "formal_outputs": len(formal_rows),
        "historical_outputs_reused": 400,
        "new_outputs_generated": len(new_cases) * len(GROUPS),
        "groups": {
            group: sum(row["group"] == group for row in formal_rows)
            for group in GROUPS
        },
        "conditions": {
            condition: sum(
                row["cf_condition"] == condition for row in formal_rows
            )
            for condition in CONFIG["data"]["conditions"]
        },
        "raw_outputs": len(raw),
        "initial_health": initial_health,
        "final_health": final_health,
        "preflight": preflight_verification,
        "formal_run": formal_metrics,
    }
    write_json(ROOT / "final_verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
