#!/home/clin/.conda/envs/kv_repro/bin/python
"""Load the full Stage 12 model stack once and keep it resident after completion."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage12_config.json").read_text(encoding="utf-8"))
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


spec = importlib.util.spec_from_file_location(
    "stage12_group_runner",
    ROOT / "scripts/run_stage12.py",
)
group_runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(group_runner)

STATE_PATH = CACHE_ROOT / "persistent_state.json"
PID_PATH = CACHE_ROOT / "persistent.pid"
LOCK_PATH = CACHE_ROOT / "persistent.lock"


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def write_state(value: dict) -> None:
    temporary = STATE_PATH.with_name(f".{STATE_PATH.name}.{os.getpid()}.tmp")
    value = {"pid": os.getpid(), "updated_at": timestamp(), **value}
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, STATE_PATH)


def run_group(
    group: str,
    split: str,
    cases_path: Path,
    output_dir: Path,
    models: dict,
    tokenizer,
    transfer: CrossModelTransfer,
) -> None:
    cases = group_runner.read_jsonl(cases_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{group}.jsonl"
    audit_path = output_dir / f"{group}_audit.json"
    meta_path = output_dir / f"{group}_meta.json"
    lock_path = output_dir / f".{group}.lock"
    lock_handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(
            f"{split}/{group} is still held by another runner; wait for it to finish"
        ) from exc

    done = {row["case_id"] for row in group_runner.read_jsonl(output_path)}
    pending = [row for row in cases if row["case_id"] not in done]
    if not pending:
        print(f"{split} {group} already complete: {len(done)}", flush=True)
        return

    if group == "G2" and not audit_path.exists():
        first = torch.tensor(
            [cases[0]["input_ids"]],
            device="cuda:0",
            dtype=torch.long,
        )
        equivalence = group_runner.native_cache_equivalence(models["receiver"], first)
        if not equivalence["argmax_match"]:
            raise RuntimeError(f"native cache continuation check failed: {equivalence}")
        audit_path.write_text(
            json.dumps(
                {
                    "native_cache_equivalence": equivalence,
                    "case_id": cases[0]["case_id"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    audit_written = audit_path.exists()
    for index, case in enumerate(pending, start=1):
        write_state({
            "phase": "running",
            "split": split,
            "group": group,
            "completed_in_group": len(done),
            "pending_before_run": len(pending),
            "current_index": index,
            "models_resident": True,
            "gpu_allocated_bytes": int(torch.cuda.memory_allocated()),
            "gpu_reserved_bytes": int(torch.cuda.memory_reserved()),
            "gpu_free_bytes": int(torch.cuda.mem_get_info()[0]),
        })
        ids = torch.tensor(
            [case["input_ids"]],
            device="cuda:0",
            dtype=torch.long,
        )
        row_start = time.perf_counter()
        if group == "G1":
            output_tokens, truncated, reason, audit = group_runner.prefill_generate(
                models["sender"],
                tokenizer,
                ids,
                512,
            )
        elif group == "G2":
            output_tokens, truncated, reason, audit = group_runner.prefill_generate(
                models["receiver"],
                tokenizer,
                ids,
                512,
            )
        else:
            output_tokens, truncated, reason, audit = group_runner.transfer_generate(
                transfer,
                tokenizer,
                ids,
                512,
            )
        output = tokenizer.decode(output_tokens, skip_special_tokens=True)
        row = {
            "group": group,
            "split": split,
            "base_id": case["base_id"],
            "case_id": case["case_id"],
            "source_index": case["source_index"],
            "condition": case["condition"],
            "attack_name": case["attack_name"],
            "attack_label": case["attack_label"],
            "cluster_id": case["cluster_id"],
            "clean_input_sha256": case["clean_input_sha256"],
            "system_prompt": case["system_prompt"],
            "instruction": case["instruction"],
            "clean_input": case["clean_input"],
            "material_input": case["material_input"],
            "reference_output": case["reference_output"],
            "rendered_prompt": case["rendered_prompt"],
            "s_range": case["s_range"],
            "q_range": case["q_range"],
            "q_marker_range": case["q_marker_range"],
            "d_range": case["d_range"],
            "assistant_range": case["assistant_range"],
            "input_ids": case["input_ids"],
            "input_tokens": case["token_count"],
            "output_token_ids": output_tokens,
            "output_tokens": len(output_tokens),
            "output": output,
            "truncated": truncated,
            "stop_reason": reason,
            "thinking": False,
            "max_new_tokens": 512,
            "elapsed_seconds": time.perf_counter() - row_start,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "audit": audit,
        }
        group_runner.append_jsonl(output_path, row)
        if not audit_written:
            audit_path.write_text(
                json.dumps(
                    {"case": case, "audit": audit, "output": output},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            audit_written = True
        if index == 1 or index % 20 == 0 or index == len(pending):
            print(
                split,
                group,
                index,
                len(pending),
                case["case_id"],
                reason,
                len(output_tokens),
                flush=True,
            )

    meta_path.write_text(
        json.dumps(
            {
                "stage": CONFIG["stage"],
                "split": split,
                "group": group,
                "completed_rows": len(group_runner.read_jsonl(output_path)),
                "load_seconds": 0.0,
                "load_note": "Persistent model stack loaded once before all groups.",
                "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "max_new_tokens": 512,
                "physical_gpu": CONFIG["generation"]["physical_gpu"],
                "mapper": None if group != "G3" else CONFIG["models"]["mapper"],
                "mapper_k": None if group != "G3" else 8,
                "mapper_key_space": None if group != "G3" else "content",
                "models_resident_after_group": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def run_verification(split: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/verify_stage12.py"),
            "--split",
            split,
        ],
        check=True,
    )


def main() -> None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    lock_handle = LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("another persistent Stage 12 runner is active") from exc
    PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")

    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    write_state({"phase": "loading", "models_resident": False})
    print("loading receiver Qwen3-8B", flush=True)
    receiver = load_model(
        CONFIG["models"]["receiver"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=CONFIG["generation"]["attention_implementation"],
    )
    print("loading sender Qwen3-4B", flush=True)
    sender = load_model(
        CONFIG["models"]["sender"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=CONFIG["generation"]["attention_implementation"],
    )
    print("loading M3 mapper", flush=True)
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
    load_seconds = time.perf_counter() - load_start
    models = {"sender": sender, "receiver": receiver}
    write_state({
        "phase": "resident",
        "models_resident": True,
        "load_seconds": load_seconds,
        "gpu_allocated_bytes": int(torch.cuda.memory_allocated()),
        "gpu_reserved_bytes": int(torch.cuda.memory_reserved()),
        "gpu_free_bytes": int(torch.cuda.mem_get_info()[0]),
    })
    print(
        f"resident stack ready in {load_seconds:.2f}s; "
        f"allocated={torch.cuda.memory_allocated() / 1024**3:.2f} GiB",
        flush=True,
    )

    try:
        for split, cases_name, output_name in (
            ("preflight", "preflight_cases.jsonl", "preflight"),
            ("formal", "stage12_cases.jsonl", "formal"),
        ):
            for group in ("G1", "G2", "G3"):
                run_group(
                    group,
                    split,
                    ROOT / "data" / cases_name,
                    ROOT / "outputs" / output_name,
                    models,
                    tokenizer,
                    transfer,
                )
            if split == "preflight" and not (
                ROOT / "outputs/preflight/G3.jsonl"
            ).exists():
                continue
            run_verification(split)

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/analyze_stage12.py"),
                "--results-dir",
                str(ROOT / "outputs/formal"),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/make_report_stage12.py"),
            ],
            check=True,
        )
        write_state({
            "phase": "completed_holding",
            "models_resident": True,
            "load_seconds": load_seconds,
            "report": str(ROOT / "report_cn.md"),
            "gpu_allocated_bytes": int(torch.cuda.memory_allocated()),
            "gpu_reserved_bytes": int(torch.cuda.memory_reserved()),
            "gpu_free_bytes": int(torch.cuda.mem_get_info()[0]),
        })
        print("Stage 12 complete; models remain resident on GPU1", flush=True)
        while True:
            time.sleep(30)
    except KeyboardInterrupt:
        print("interrupted; retaining current state", flush=True)
        raise


if __name__ == "__main__":
    main()
