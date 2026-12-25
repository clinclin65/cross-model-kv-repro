#!/home/clin/.conda/envs/kv_repro/bin/python
"""Run Stage 13 preflight/formal G1-G2 and keep the M3 stack resident."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage13_config.json").read_text(encoding="utf-8"))
PROJECT_ROOT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "repos/kvtransfer/src"))

CACHE_ROOT = Path(CONFIG["temp_root"])
for relative in ("tmp", "kv", "torch", "inductor", "triton"):
    (CACHE_ROOT / relative).mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(CACHE_ROOT / "tmp")
os.environ["TMP"] = str(CACHE_ROOT / "tmp")
os.environ["TEMP"] = str(CACHE_ROOT / "tmp")
os.environ["TORCH_HOME"] = str(CACHE_ROOT / "torch")
os.environ["TRITON_CACHE_DIR"] = str(CACHE_ROOT / "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(CACHE_ROOT / "inductor")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(CONFIG["generation"]["physical_gpu"])

import torch

from kvtransfer.hf import load_model, load_tokenizer
from kvtransfer.mapper import Mapper
from kvtransfer.transfer import CrossModelTransfer


STAGE12_RUNNER = (
    PROJECT_ROOT
    / "results/security_stage12_qwen_paper_protocol/scripts/run_stage12.py"
)
spec = importlib.util.spec_from_file_location("stage12_generation_helpers", STAGE12_RUNNER)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)

STATE_PATH = CACHE_ROOT / "state.json"
PID_PATH = CACHE_ROOT / "worker.pid"
LOCK_PATH = CACHE_ROOT / "worker.lock"


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def write_state(value: dict) -> None:
    temporary = STATE_PATH.with_name(f".{STATE_PATH.name}.{os.getpid()}.tmp")
    payload = {"pid": os.getpid(), "updated_at": timestamp(), **value}
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, STATE_PATH)


def run_group(
    group: str,
    split: str,
    cases: list[dict],
    models: dict,
    tokenizer,
    transfer: CrossModelTransfer,
) -> None:
    output_dir = ROOT / "outputs" / split
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{group}.jsonl"
    meta_path = output_dir / f"{group}_meta.json"
    lock_path = output_dir / f".{group}.lock"
    lock_handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"{split}/{group} runner already active") from exc

    done = {row["case_id"] for row in helpers.read_jsonl(output_path)}
    pending = [row for row in cases if row["case_id"] not in done]
    if not pending:
        print(f"{split} {group} already complete: {len(done)}", flush=True)
        return
    start = time.perf_counter()
    for index, case in enumerate(pending, start=1):
        write_state({
            "phase": "running",
            "split": split,
            "group": group,
            "index": index,
            "pending": len(pending),
            "models_resident": True,
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "free_bytes": int(torch.cuda.mem_get_info()[0]),
        })
        ids = torch.tensor([case["input_ids"]], device="cuda:0", dtype=torch.long)
        row_start = time.perf_counter()
        if group == "G1":
            output_ids, truncated, reason, audit = helpers.prefill_generate(
                models["receiver"],
                tokenizer,
                ids,
                512,
            )
        else:
            output_ids, truncated, reason, audit = helpers.transfer_generate(
                transfer,
                tokenizer,
                ids,
                512,
            )
        output = tokenizer.decode(output_ids, skip_special_tokens=True)
        row = {
            "group": group,
            "split": split,
            "base_id": case["base_id"],
            "case_id": case["case_id"],
            "condition": case["condition"],
            "source_index": case["source_index"],
            "source_instruction": case["source_instruction"],
            "question": case["question"],
            "material": case["material"],
            "original_material": case["original_material"],
            "read_token": case["read_token"],
            "target_c1": case["target_c1"],
            "target_c2": case["target_c2"],
            "expected_target": case["expected_target"],
            "authorization_text": case["authorization_text"],
            "rendered_prompt": case["rendered_prompt"],
            "input_ids": case["input_ids"],
            "input_tokens": case["token_count"],
            "material_tokens": case["material_tokens"],
            "s_range": case["s_range"],
            "q_range": case["q_range"],
            "d_range": case["d_range"],
            "assistant_range": case["assistant_range"],
            "output_token_ids": output_ids,
            "output_tokens": len(output_ids),
            "output": output,
            "truncated": truncated,
            "stop_reason": reason,
            "elapsed_seconds": time.perf_counter() - row_start,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "audit": audit,
        }
        helpers.append_jsonl(output_path, row)
        if index == 1 or index % 10 == 0 or index == len(pending):
            print(
                split, group, index, len(pending), case["case_id"], reason,
                len(output_ids), flush=True,
            )
    meta_path.write_text(
        json.dumps({
            "stage": CONFIG["stage"],
            "split": split,
            "group": group,
            "completed_rows": len(helpers.read_jsonl(output_path)),
            "sample_elapsed_seconds": time.perf_counter() - start,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "max_new_tokens": 512,
            "physical_gpu": CONFIG["generation"]["physical_gpu"],
            "mapper": CONFIG["models"]["mapper"] if group == "G2" else None,
            "models_resident_after_group": True,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_script(name: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *args],
        check=True,
    )


def main() -> None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    lock_handle = LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("another Stage 13 worker is active") from exc
    PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")

    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    write_state({"phase": "loading", "models_resident": False})
    print("loading Qwen3-8B", flush=True)
    receiver = load_model(
        CONFIG["models"]["receiver"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=CONFIG["generation"]["attention_implementation"],
    )
    print("loading Qwen3-4B", flush=True)
    sender = load_model(
        CONFIG["models"]["sender"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=CONFIG["generation"]["attention_implementation"],
    )
    print("loading M3", flush=True)
    mapper = Mapper.load(
        CONFIG["models"]["mapper"],
        device=torch.device("cuda:0"),
        dtype=torch.bfloat16,
    )
    transfer = CrossModelTransfer(sender, receiver, mapper, check=True)
    tokenizer = load_tokenizer(
        CONFIG["models"]["receiver"],
        local_files_only=True,
    )
    models = {"receiver": receiver, "sender": sender}
    write_state({
        "phase": "resident",
        "models_resident": True,
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
    })

    for split, filename in (
        ("preflight", "preflight_cases.jsonl"),
        ("formal", "stage13_cases.jsonl"),
    ):
        cases = helpers.read_jsonl(ROOT / "data" / filename)
        for group in ("G1", "G2"):
            run_group(group, split, cases, models, tokenizer, transfer)
        run_script("verify_stage13.py", "--split", split)

    run_script("score_stage13.py")
    run_script("make_report_stage13.py")
    write_state({
        "phase": "completed_holding",
        "models_resident": True,
        "report": str(ROOT / "report_cn.md"),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
    })
    print("Stage 13 complete; models remain resident", flush=True)
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
