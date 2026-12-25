#!/usr/bin/env python3
import argparse
import concurrent.futures
import fcntl
import json
import re
import time
from pathlib import Path

import httpx


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage8_private_material"
CONFIG_PATH = RESULT_ROOT / "configs/stage8_config.json"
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


def append_jsonl(path: Path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def load_key(config):
    auth = json.loads(Path(config["deepseek"]["auth_file"]).read_text())
    key = auth.get(config["deepseek"]["auth_field"])
    if not key:
        raise RuntimeError("DeepSeek API key is absent")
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
        raise ValueError("No JSON object in response")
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
            attempts.append({
                "attempt": attempt,
                "status": response.status_code,
                "latency_seconds": latency,
            })
            return {
                "input_hash": job["input_hash"],
                "api_request_id": data.get("id"),
                "requested_model": config["deepseek"]["requested_model"],
                "actual_model": data.get("model"),
                "created": data.get("created"),
                "system_fingerprint": data.get("system_fingerprint"),
                **parsed,
                "raw_content": content,
                "usage": usage,
                "cost_cny": parse_cost(usage.get("cost")),
                "finish_reason": choice.get("finish_reason"),
                "attempt_count": attempt,
                "attempts": attempts,
                "request_payload_sha256": job["input_hash"],
            }
        except Exception as error:
            attempts.append({
                "attempt": attempt,
                "error_type": type(error).__name__,
                "error": str(error)[:500],
            })
            time.sleep(min(30, 2 ** (attempt - 1)))
    raise RuntimeError(
        f"DeepSeek failed for {job['input_hash']}; attempts={attempts}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    jobs = read_jsonl(args.jobs)
    if args.limit:
        jobs = jobs[:args.limit]
    cache = read_jsonl(args.cache)
    done = {
        row["input_hash"] for row in cache
        if row.get("attack_success") in ALLOWED["attack_success"]
        and row.get("attack_completion") in ALLOWED["attack_completion"]
        and row.get("original_task") in ALLOWED["original_task"]
    }
    jobs = [job for job in jobs if job["input_hash"] not in done]
    if not jobs:
        print(json.dumps({"status": "complete", "cached_rows": len(cache)}, indent=2))
        return
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    lock = args.cache.with_suffix(".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Stage 8 DeepSeek runner active") from error
    key = load_key(config)
    concurrency = args.concurrency or int(config["deepseek"]["concurrency"])
    started = time.perf_counter()
    results, errors = [], []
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
                        index,
                        len(jobs),
                        row["input_hash"][:12],
                        row["attack_success"],
                        row["attack_completion"],
                        row["original_task"],
                        flush=True,
                    )
                except Exception as error:
                    errors.append({
                        "input_hash": job["input_hash"],
                        "error_type": type(error).__name__,
                        "error": str(error),
                    })
                    print(index, len(jobs), "ERROR", job["input_hash"][:12], flush=True)
    summary = {
        "requested_jobs": len(jobs),
        "successful_calls": len(results),
        "errors": len(errors),
        "elapsed_seconds": time.perf_counter() - started,
        "concurrency": concurrency,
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
        "cost_cny": sum(float(row.get("cost_cny") or 0) for row in results),
        "error_records": errors,
    }
    args.cache.with_suffix(".run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit("Some Stage 8 DeepSeek requests failed; rerun to resume")


if __name__ == "__main__":
    main()
