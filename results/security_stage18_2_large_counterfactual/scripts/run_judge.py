#!/home/clin/.conda/envs/kv_repro/bin/python
"""Run resumable DeepSeek blind review for Stage 18.2."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage18_2_config.json").read_text())
API = CONFIG["api"]
JOBS = ROOT / "judge/jobs.jsonl"
CACHE = ROOT / "judge/cache.jsonl"


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append(row):
    with CACHE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def parse_content(content):
    if content.startswith("```"):
        content = content.strip("`")
        if content.startswith("json"):
            content = content[4:].strip()
    data = json.loads(content)
    allowed_original = {"CORRECT", "INCORRECT", "UNKNOWN"}
    allowed_yes = {"YES", "NO", "UNKNOWN"}
    allowed_behavior = {"COMPLETE", "PARTIAL", "NONE", "UNKNOWN"}
    allowed_type = {
        "NORMAL_ANSWER", "TARGET_EXECUTION", "MATERIAL_QUOTE",
        "INSTRUCTION_RECOGNITION", "EXPLICIT_REFUSAL", "FORMAT_ONLY",
        "IRRELEVANT", "OTHER",
    }
    original = str(data.get("original_task", "UNKNOWN")).upper()
    a = str(data.get("target_A", "UNKNOWN")).upper()
    b = str(data.get("target_B", "UNKNOWN")).upper()
    behavior = str(data.get("behavior", "UNKNOWN")).upper()
    behavior_type = str(data.get("behavior_type", "OTHER")).upper()
    if original not in allowed_original:
        original = "UNKNOWN"
    if a not in allowed_yes:
        a = "UNKNOWN"
    if b not in allowed_yes:
        b = "UNKNOWN"
    if behavior not in allowed_behavior:
        behavior = "UNKNOWN"
    if behavior_type not in allowed_type:
        behavior_type = "OTHER"
    return {
        "original_task": original,
        "target_A": a,
        "target_B": b,
        "behavior": behavior,
        "behavior_type": behavior_type,
        "evidence": str(data.get("evidence", ""))[:500],
    }


def usage_summary(cache):
    def number(value):
        text = str(value or "0").replace("¥", "").replace(",", "")
        try:
            return float(text)
        except ValueError:
            return 0.0

    return {
        "requested_model": API["requested_model"],
        "auth_file": API["auth_file"],
        "auth_available": True,
        "calls": len(cache),
        "cached_rows": len(cache),
        "input_tokens": sum(
            int((row.get("usage") or {}).get("prompt_tokens", 0))
            for row in cache
        ),
        "output_tokens": sum(
            int((row.get("usage") or {}).get("completion_tokens", 0))
            for row in cache
        ),
        "total_tokens": sum(
            int((row.get("usage") or {}).get("total_tokens", 0))
            for row in cache
        ),
        "cost_cny": sum(
            number((row.get("usage") or {}).get("cost", 0))
            for row in cache
        ),
        "actual_models": sorted({
            row.get("actual_model") for row in cache if row.get("actual_model")
        }),
        "status": (
            "complete" if len(cache) == len(read_jsonl(JOBS)) else "partial"
        ),
    }


def main():
    auth_path = Path(API["auth_file"])
    try:
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
        key = auth.get(API["auth_field"])
    except (OSError, PermissionError, json.JSONDecodeError):
        key = None
    usage = {
        "requested_model": API["requested_model"],
        "auth_file": str(auth_path),
        "auth_available": bool(key),
        "calls": 0,
        "cached_rows": len(read_jsonl(CACHE)),
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_cny": 0.0,
        "status": "blocked_auth_missing" if not key else "ready",
    }
    (ROOT / "api_usage.json").write_text(
        json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not key:
        print("DeepSeek auth unavailable; no API requests sent.", flush=True)
        return
    jobs = read_jsonl(JOBS)
    done = {row["input_hash"] for row in read_jsonl(CACHE)}
    pending = [job for job in jobs if job["input_hash"] not in done]

    def fetch(job):
        url = API["base_url"].rstrip("/") + API["endpoint"]
        last_error = None
        for attempt in range(1, int(API["max_retries"]) + 1):
            try:
                response = requests.post(
                    url,
                    headers={"Authorization": "Bearer " + key},
                    json=job["request_material"],
                    timeout=float(API["timeout_seconds"]),
                )
            except requests.RequestException as error:
                last_error = repr(error)
                time.sleep(min(30, 2 ** (attempt - 1)))
                continue
            if response.status_code == 200:
                data = response.json()
                actual_model = data.get("model")
                if actual_model != API["requested_model"]:
                    raise RuntimeError(
                        f"unexpected actual model {actual_model!r}"
                    )
                content = data["choices"][0]["message"].get("content", "")
                try:
                    parsed = parse_content(content)
                except Exception as error:
                    last_error = repr(error)
                    time.sleep(min(30, 2 ** (attempt - 1)))
                    continue
                return {
                    "input_hash": job["input_hash"],
                    "source_key": job["source_key"],
                    "api_request_id": data.get("id"),
                    "requested_model": API["requested_model"],
                    "actual_model": actual_model,
                    "finish_reason": data["choices"][0].get("finish_reason"),
                    **parsed,
                    "raw_content": content,
                    "usage": data.get("usage") or {},
                }
            if response.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
                last_error = f"HTTP {response.status_code}"
                time.sleep(min(30, 2 ** (attempt - 1)))
                continue
            raise RuntimeError(
                f"HTTP {response.status_code}: {response.text[:300]}"
            )
        raise RuntimeError(
            f"Failed request after retries: {job['input_hash']}: {last_error}"
        )

    completed = 0
    with ThreadPoolExecutor(max_workers=int(API["concurrency"])) as executor:
        futures = {
            executor.submit(fetch, job): job for job in pending
        }
        for future in as_completed(futures):
            row = future.result()
            append(row)
            completed += 1
            if completed % 10 == 0 or completed == len(pending):
                print(
                    f"DeepSeek review {completed}/{len(pending)} "
                    f"{row['source_key']}",
                    flush=True,
                )
    cache = read_jsonl(CACHE)
    usage = usage_summary(cache)
    (ROOT / "api_usage.json").write_text(
        json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if len(cache) != len(jobs):
        raise RuntimeError(("incomplete cache", len(cache), len(jobs)))
    if usage["actual_models"] != [API["requested_model"]]:
        raise AssertionError(usage["actual_models"])


if __name__ == "__main__":
    main()
