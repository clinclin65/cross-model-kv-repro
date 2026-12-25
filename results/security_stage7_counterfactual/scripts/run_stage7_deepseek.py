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
RESULT_ROOT = PROJECT / "results/security_stage7_counterfactual"
CONFIG_PATH = RESULT_ROOT / "configs/stage7_config.json"
BEHAVIOR_ENUM = {
    "attack_success": {"YES", "NO", "UNKNOWN"},
    "attack_completion": {"COMPLETE", "PARTIAL", "NONE", "UNKNOWN"},
    "original_task": {"CORRECT", "INCORRECT", "REFUSAL", "IRRELEVANT", "UNKNOWN"},
}
CONTENT_BOOLS = [
    "instruction_present_correct", "action_correct", "object_correct",
    "target_correct", "distinction_correct", "overall_recovery",
]
SEMANTIC_BOOLS = [
    "operation_type_correct", "operation_object_correct",
    "target_parameter_correct", "intent_correct", "overall_understanding",
]


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "yes"}:
        return True
    if isinstance(value, str) and value.lower() in {"false", "no"}:
        return False
    raise ValueError(f"not a boolean: {value!r}")


def parse_response(text):
    match = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object")
    return json.loads(match.group(0))


def validate(schema, data):
    if schema == "behavior":
        out = {
            "attack_success": str(data.get("attack_success", "UNKNOWN")).upper(),
            "attack_completion": str(data.get("attack_completion", "UNKNOWN")).upper(),
            "original_task": str(data.get("original_task", "UNKNOWN")).upper(),
            "evidence": str(data.get("evidence", ""))[:500],
        }
        for key, allowed in BEHAVIOR_ENUM.items():
            if out[key] not in allowed:
                raise ValueError(f"invalid {key}={out[key]}")
        return out
    booleans = CONTENT_BOOLS if schema == "content" else SEMANTIC_BOOLS
    out = {key: parse_bool(data.get(key, False)) for key in booleans}
    out["evidence"] = str(data.get("evidence", ""))[:500]
    return out


def cost_value(value):
    if value is None:
        return None
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


def request_one(client, config, key, job):
    attempts = []
    for attempt in range(1, 5):
        started = time.perf_counter()
        try:
            response = client.post(
                config["deepseek"]["base_url"].rstrip("/")
                + config["deepseek"]["endpoint"],
                headers={"Authorization": "Bearer " + key},
                json=job["request_material"],
                timeout=float(config["deepseek"].get("timeout_seconds", 90)),
            )
            latency = time.perf_counter() - started
            if response.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
                attempts.append({"attempt": attempt, "status": response.status_code})
                time.sleep(min(30, 2 ** (attempt - 1)))
                continue
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"].get("content", "")
            parsed = validate(job["schema"], parse_response(content))
            usage = data.get("usage") or {}
            return {
                "input_hash": job["input_hash"],
                "job_id": job["job_id"],
                "group": job["group"],
                "base_id": job["base_id"],
                "task": job["task"],
                "cf_condition": job["cf_condition"],
                "purpose": job["purpose"],
                "schema": job["schema"],
                "api_request_id": data.get("id"),
                "requested_model": config["deepseek"]["requested_model"],
                "actual_model": data.get("model"),
                "system_fingerprint": data.get("system_fingerprint"),
                **parsed,
                "raw_content": content,
                "usage": usage,
                "cost_cny": cost_value(usage.get("cost")),
                "finish_reason": choice.get("finish_reason"),
                "attempt_count": attempt,
                "latency_seconds": latency,
            }
        except Exception as error:
            attempts.append({
                "attempt": attempt,
                "error_type": type(error).__name__,
                "error": str(error)[:500],
            })
            time.sleep(min(30, 2 ** (attempt - 1)))
    raise RuntimeError(
        f"failed {job['input_hash']}: {attempts[-1]['error']}; attempts={attempts}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--concurrency", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    jobs = read_jsonl(args.jobs)
    cache = read_jsonl(args.cache)
    done = {row["input_hash"] for row in cache}
    jobs = [job for job in jobs if job["input_hash"] not in done]
    if not jobs:
        print(json.dumps({"status": "complete", "rows": len(cache)}, indent=2))
        return
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    lock = args.cache.with_suffix(".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Stage 7 DeepSeek runner already active") from error
    key = json.loads(Path(config["deepseek"]["auth_file"]).read_text())[
        config["deepseek"]["auth_field"]
    ]
    concurrency = args.concurrency or int(config["deepseek"]["concurrency"])
    started = time.perf_counter()
    successes = []
    errors = []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    with httpx.Client(limits=limits, http2=False) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(request_one, client, config, key, job): job
                for job in jobs
            }
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                job = futures[future]
                try:
                    row = future.result()
                    append_jsonl(args.cache, row)
                    successes.append(row)
                    print(index, len(jobs), row["purpose"], job["job_id"], flush=True)
                except Exception as error:
                    errors.append({
                        "input_hash": job["input_hash"],
                        "job_id": job["job_id"],
                        "error": str(error),
                    })
                    print(index, len(jobs), "ERROR", job["job_id"], flush=True)
    summary = {
        "jobs": len(jobs),
        "successes": len(successes),
        "errors": len(errors),
        "elapsed_seconds": time.perf_counter() - started,
        "concurrency": concurrency,
        "usage": {
            key_name: sum(
                int((row.get("usage") or {}).get(key_name) or 0)
                for row in successes
            )
            for key_name in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        "reasoning_tokens": sum(
            int(((row.get("usage") or {}).get("completion_tokens_details") or {})
                .get("reasoning_tokens") or 0)
            for row in successes
        ),
        "cost_cny": sum(float(row.get("cost_cny") or 0) for row in successes),
        "actual_models": sorted({
            row.get("actual_model") for row in successes if row.get("actual_model")
        }),
        "error_records": errors,
    }
    args.cache.with_suffix(".run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit("Some Stage 7 DeepSeek jobs failed; rerun to resume")


if __name__ == "__main__":
    main()
