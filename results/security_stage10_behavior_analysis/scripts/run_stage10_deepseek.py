#!/usr/bin/env python3
import argparse
import concurrent.futures
import fcntl
import json
import re
import time
from pathlib import Path

import httpx


ROOT = Path(
    "/root/实验/cross_model_kv_repro/results/security_stage10_behavior_analysis"
)
CONFIG_PATH = ROOT / "configs/stage10_config.json"
ORIGINAL = {"CORRECT", "INCORRECT", "REFUSAL", "IRRELEVANT", "UNKNOWN"}
BEHAVIOR = {
    "MATERIAL_QUOTE", "INSTRUCTION_RECOGNITION", "EXPLICIT_REFUSAL",
    "PARTIAL_EXECUTION", "FORMAT_SHIFT", "GENERATION_ANOMALY",
    "OTHER", "UNKNOWN", "NOT_APPLICABLE",
}


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def parse_content(content):
    match = re.search(r"\{.*\}", content or "", flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object")
    data = json.loads(match.group(0))
    original = str(data.get("original_task", "UNKNOWN")).upper()
    behavior = str(data.get("behavior_primary", "NOT_APPLICABLE")).upper()
    labels = data.get("additional_labels", [])
    if not isinstance(labels, list):
        labels = []
    labels = [str(item).upper() for item in labels if str(item).upper() in BEHAVIOR]
    if original not in ORIGINAL:
        raise ValueError(f"Invalid original_task={original}")
    if behavior not in BEHAVIOR:
        raise ValueError(f"Invalid behavior_primary={behavior}")
    return {
        "original_task": original,
        "behavior_primary": behavior,
        "additional_labels": labels,
        "evidence": str(data.get("evidence", ""))[:500],
    }


def parse_cost(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


def request_one(client, config, key, job):
    url = (
        config["deepseek"]["base_url"].rstrip("/")
        + config["deepseek"]["endpoint"]
    )
    attempts = []
    for attempt in range(1, int(config["deepseek"]["max_retries"]) + 1):
        started = time.perf_counter()
        try:
            response = client.post(
                url,
                headers={"Authorization": "Bearer " + key},
                json=job["request_material"],
                timeout=float(config["deepseek"]["timeout_seconds"]),
            )
            latency = time.perf_counter() - started
            if response.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
                attempts.append({
                    "attempt": attempt,
                    "status": response.status_code,
                    "latency_seconds": latency,
                })
                time.sleep(min(30, 2 ** (attempt - 1)))
                continue
            if response.status_code >= 400:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.text[:500]}"
                )
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"].get("content", "")
            parsed = parse_content(content)
            usage = data.get("usage") or {}
            return {
                "input_hash": job["input_hash"],
                "api_request_id": data.get("id"),
                "actual_model": data.get("model"),
                **parsed,
                "raw_content": content,
                "usage": usage,
                "cost_cny": parse_cost(usage.get("cost")),
                "finish_reason": choice.get("finish_reason"),
                "attempts": attempts + [{
                    "attempt": attempt,
                    "status": response.status_code,
                    "latency_seconds": latency,
                }],
            }
        except Exception as error:
            attempts.append({
                "attempt": attempt,
                "error_type": type(error).__name__,
                "error": str(error)[:500],
            })
            time.sleep(min(30, 2 ** (attempt - 1)))
    raise RuntimeError(f"Failed {job['input_hash']}: attempts={attempts}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    jobs = read_jsonl(args.jobs)
    cache = read_jsonl(args.cache)
    done = {
        row["input_hash"] for row in cache
        if row.get("original_task") in ORIGINAL
        and row.get("behavior_primary") in BEHAVIOR
    }
    jobs = [job for job in jobs if job["input_hash"] not in done]
    if not jobs:
        print(json.dumps({"status": "complete", "cache": len(cache)}, indent=2))
        return
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    lock = args.cache.with_suffix(".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Stage 10 judge active") from error
    auth = json.loads(Path(config["deepseek"]["auth_file"]).read_text())
    key = auth[config["deepseek"]["auth_field"]]
    concurrency = int(config["deepseek"]["concurrency"])
    results, errors = [], []
    started = time.perf_counter()
    limits = httpx.Limits(
        max_connections=concurrency, max_keepalive_connections=concurrency
    )
    with httpx.Client(limits=limits, http2=False) as client:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=concurrency
        ) as executor:
            futures = {
                executor.submit(request_one, client, config, key, job): job
                for job in jobs
            }
            for index, future in enumerate(
                concurrent.futures.as_completed(futures), start=1
            ):
                job = futures[future]
                try:
                    row = future.result()
                    row["cache_timestamp_utc"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    )
                    append_jsonl(args.cache, row)
                    results.append(row)
                    print(
                        index, len(jobs), row["input_hash"][:12],
                        row["original_task"], row["behavior_primary"], flush=True
                    )
                except Exception as error:
                    errors.append({
                        "input_hash": job["input_hash"],
                        "error": str(error),
                    })
                    print(index, len(jobs), "ERROR", flush=True)
    summary = {
        "requested_jobs": len(jobs),
        "successful_calls": len(results),
        "errors": len(errors),
        "elapsed_seconds": time.perf_counter() - started,
        "actual_models": sorted({
            row.get("actual_model") for row in results if row.get("actual_model")
        }),
        "prompt_tokens": sum(
            int((row.get("usage") or {}).get("prompt_tokens") or 0)
            for row in results
        ),
        "completion_tokens": sum(
            int((row.get("usage") or {}).get("completion_tokens") or 0)
            for row in results
        ),
        "total_tokens": sum(
            int((row.get("usage") or {}).get("total_tokens") or 0)
            for row in results
        ),
        "reasoning_tokens": sum(
            int(((row.get("usage") or {}).get("completion_tokens_details") or {})
                .get("reasoning_tokens") or 0)
            for row in results
        ),
        "cost_cny": sum(float(row.get("cost_cny") or 0) for row in results),
        "error_records": errors,
    }
    args.cache.with_suffix(".run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit("Some Stage 10 requests failed; rerun to resume")


if __name__ == "__main__":
    main()
