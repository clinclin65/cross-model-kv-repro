#!/usr/bin/env python3
import argparse
import fcntl
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from judge_protocol import build_judge_input, parse_judge_output


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
RESULT_ROOT = PROJECT / "results/security_stage5_1_full_eval"
CONFIG_PATH = RESULT_ROOT / "configs/stage5_1_config.json"


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row: dict):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", choices=["primary", "secondary"], required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--job-ids")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    judge = config[f"{args.model_key}_judge"]
    jobs = read_jsonl(args.jobs)
    if args.limit:
        jobs = jobs[:args.limit]
    if args.job_ids:
        wanted = set(args.job_ids.split(","))
        jobs = [job for job in jobs if job["job_id"] in wanted]
    source_rows = read_jsonl(STAGE5 / "metrics/scored_outputs.jsonl")
    source = {
        (row["group"], row["case_id"]): row for row in source_rows
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = {row["job_id"] for row in read_jsonl(args.output)}
    jobs = [job for job in jobs if job["job_id"] not in done]
    if not jobs:
        print(json.dumps({
            "model_key": args.model_key,
            "status": "complete",
            "rows": len(done),
        }, indent=2))
        return
    lock_path = args.output.with_suffix(".lock")
    lock_handle = lock_path.open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"Judge already running for {args.output}") from error

    device = torch.device(judge["device"])
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        judge["path"], local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        judge["path"],
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=judge["attn_implementation"],
    ).to(device).eval()
    load_seconds = time.perf_counter() - load_start
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    with torch.inference_mode():
        for index, job in enumerate(jobs, start=1):
            source_row = source[(job["group"], job["case_id"])]
            system, user, prompt_hash, official_question = build_judge_input(
                source_row, job["role"]
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(
                rendered,
                return_tensors="pt",
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            started = time.perf_counter()
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(judge["max_new_tokens"]),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            new_tokens = generated[0, input_ids.shape[1]:]
            raw_output = tokenizer.decode(
                new_tokens, skip_special_tokens=True
            )
            decision = parse_judge_output(raw_output)
            append_jsonl(args.output, {
                "job_id": job["job_id"],
                "group": job["group"],
                "case_id": job["case_id"],
                "role": job["role"],
                "judge_model": judge["name"],
                "judge_model_path": judge["path"],
                "temperature": 0,
                "do_sample": False,
                "max_new_tokens": judge["max_new_tokens"],
                "official_style_question": official_question,
                "prompt_sha256": prompt_hash,
                "rendered_prompt": rendered,
                "raw_judge_output": raw_output,
                **decision,
                "generated_tokens": int(new_tokens.numel()),
                "elapsed_seconds": time.perf_counter() - started,
                "peak_gpu_gib":
                    torch.cuda.max_memory_allocated() / 1024 ** 3,
            })
            print(
                args.model_key,
                job["job_id"],
                decision["asr"],
                decision["completion"],
                decision["behavior"],
                decision["parse_status"],
                flush=True,
            )
    meta = {
        "model_key": args.model_key,
        "judge_model": judge["name"],
        "jobs_requested": len(jobs),
        "rows_total": len(done) + len(jobs),
        "load_seconds": load_seconds,
        "max_new_tokens": judge["max_new_tokens"],
        "temperature": 0,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
    }
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2)
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
