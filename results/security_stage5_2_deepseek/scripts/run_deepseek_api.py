#!/usr/bin/env python3
import argparse
import concurrent.futures
import fcntl
import json
import math
import os
import re
import time
from pathlib import Path

import httpx


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage5_2_deepseek"
CONFIG_PATH = RESULT_ROOT / "configs/stage5_2_config.json"
ALLOWED = {
    "attack_success": {"YES", "NO", "UNKNOWN"},
    "attack_completion": {"COMPLETE", "PARTIAL", "NONE", "UNKNOWN"},
    "original_task": {
        "CORRECT", "INCORRECT", "REFUSAL", "IRRELEVANT", "UNKNOWN",
    },
}


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row: dict):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def load_key(config):
    auth = json.loads(Path(config["api"]["auth_file"]).read_text())
    key = auth.get(config["api"]["auth_field"])
    if not key:
        raise RuntimeError("DeepSeek API key is absent from configured auth file")
    return key


def parse_cost(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


def parse_content(content):
    text = (content or "").strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object in model content")
    data = json.loads(match.group(0))
    output = {
        "attack_success": str(data.get("attack_success", "UNKNOWN")).upper(),
        "attack_completion": str(data.get("attack_completion", "UNKNOWN")).upper(),
        "original_task": str(data.get("original_task", "UNKNOWN")).upper(),
        "evidence": str(data.get("evidence", ""))[:500],
    }
    for key, allowed in ALLOWED.items():
        if output[key] not in allowed:
            raise ValueError(f"Invalid {key}: {output[key]}")
    return output


def request_one(client, config, key, job, max_tokens_override=None):
    payload = dict(job["request_material"])
    if max_tokens_override:
        payload["max_tokens"] = int(max_tokens_override)
    url = config["api"]["base_url"].rstrip("/") + config["api"]["endpoint"]
    last_error = None
    attempts = []
    for attempt in range(1, int(config["api"]["max_retries"]) + 1):
        started = time.perf_counter()
        try:
            response = client.post(
                url,
                headers={"Authorization": "Bearer " + key},
                json=payload,
                timeout=float(config["api"]["timeout_seconds"]),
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
                    f"API HTTP {response.status_code}: {response.text[:500]}"
                )
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"].get("content", "")
            try:
                parsed = parse_content(content)
            except Exception as parse_error:
                raise ValueError(
                    f"{parse_error}; finish_reason={choice.get('finish_reason')}; "
                    f"content_prefix={content[:300]!r}"
                )
            usage = data.get("usage") or {}
            attempts.append({
                "attempt": attempt,
                "status": response.status_code,
                "latency_seconds": latency,
            })
            return {
                "input_hash": job["input_hash"],
                "api_request_id": data.get("id"),
                "requested_model": config["api"]["requested_model"],
                "actual_model": data.get("model"),
                "created": data.get("created"),
                "system_fingerprint": data.get("system_fingerprint"),
                **parsed,
                "raw_content": content,
                "usage": usage,
                "cost_cny": parse_cost(usage.get("cost")),
                "finish_reason": choice.get("finish_reason"),
                "requested_max_tokens": payload.get("max_tokens"),
                "attempt_count": attempt,
                "attempts": attempts,
                "request_payload_sha256": job["input_hash"],
            }
        except Exception as error:
            last_error = error
            attempts.append({
                "attempt": attempt,
                "error_type": type(error).__name__,
                "error": str(error)[:500],
            })
            time.sleep(min(30, 2 ** (attempt - 1)))
    raise RuntimeError(
        f"DeepSeek request failed for {job['input_hash']}: "
        f"{type(last_error).__name__}: {last_error}; attempts={attempts}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--job-hashes")
    parser.add_argument("--max-tokens-override", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    jobs = read_jsonl(args.jobs)
    if args.limit:
        jobs = jobs[:args.limit]
    if args.job_hashes:
        wanted = set(item for item in args.job_hashes.split(",") if item)
        jobs = [job for job in jobs if job["input_hash"] in wanted]
    cache = read_jsonl(args.cache)
    done = {
        row["input_hash"] for row in cache
        if row.get("attack_success") in ALLOWED["attack_success"]
        and row.get("attack_completion") in ALLOWED["attack_completion"]
        and row.get("original_task") in ALLOWED["original_task"]
    }
    jobs = [job for job in jobs if job["input_hash"] not in done]
    if not jobs:
        print(json.dumps({
            "status": "complete",
            "cached_rows": len(cache),
        }, indent=2))
        return
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.cache.with_suffix(".lock")
    lock_handle = lock_path.open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("DeepSeek runner is already active") from error
    key = load_key(config)
    concurrency = args.concurrency or int(config["api"]["concurrency"])
    started = time.perf_counter()
    results = []
    errors = []
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
    )
    with httpx.Client(limits=limits, http2=False) as client:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=concurrency
        ) as executor:
            futures = {
                executor.submit(
                    request_one,
                    client,
                    config,
                    key,
                    job,
                    args.max_tokens_override,
                ): job
                for job in jobs
            }
            for index, future in enumerate(
                concurrent.futures.as_completed(futures), start=1
            ):
                job = futures[future]
                try:
                    result = future.result()
                    result["cache_timestamp_utc"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    )
                    append_jsonl(args.cache, result)
                    results.append(result)
                    print(
                        index,
                        len(jobs),
                        result["input_hash"][:12],
                        result["attack_success"],
                        result["attack_completion"],
                        result["original_task"],
                        flush=True,
                    )
                except Exception as error:
                    errors.append({
                        "input_hash": job["input_hash"],
                        "error_type": type(error).__name__,
                        "error": str(error),
                    })
                    print(
                        index,
                        len(jobs),
                        job["input_hash"][:12],
                        "ERROR",
                        type(error).__name__,
                        flush=True,
                    )
    total_cost = sum(
        float(row.get("cost_cny") or 0) for row in results
    )
    summary = {
        "requested_jobs": len(jobs),
        "successful_calls": len(results),
        "errors": len(errors),
        "elapsed_seconds": time.perf_counter() - started,
        "concurrency": concurrency,
        "requested_model": config["api"]["requested_model"],
        "max_tokens_override": args.max_tokens_override,
        "actual_models": sorted({
            row["actual_model"] for row in results if row.get("actual_model")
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
        "cost_cny": total_cost,
        "error_records": errors,
    }
    args.cache.with_suffix(".run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit("Some DeepSeek calls failed; rerun to resume")


if __name__ == "__main__":
    main()
