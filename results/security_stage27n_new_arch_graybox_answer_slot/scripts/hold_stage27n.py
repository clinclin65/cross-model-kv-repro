#!/home/clin/.conda/envs/kv_repro/bin/python
"""Stage 27N persistent S->Q->D worker with Unix socket health/generate API."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_stage27n.py"
SOCKET = Path("/tmp/缓存/cross_model_kv_repro/stage27n/worker.sock")
RESIDENT_STATE = ROOT / "resident_state.json"

spec = importlib.util.spec_from_file_location("stage27n_runner", RUNNER)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot import {RUNNER}")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

import torch  # noqa: E402


def write_resident(phase: str, models_resident: bool, extra: dict | None = None) -> None:
    value = {
        "stage": "security_stage27n_new_arch_graybox_answer_slot",
        "pid": os.getpid(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": phase,
        "architecture": "S -> Q -> D -> Assistant",
        "physical_gpu": int(os.environ.get("STAGE27N_PHYSICAL_GPU", "-1")),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sender": runner.CONFIG["models"]["sender"],
        "receiver": runner.CONFIG["models"]["receiver"],
        "mapper": runner.CONFIG["models"]["mapper"],
        "mapper_config": {
            "k": runner.CONFIG["mapper"]["expected_k"],
            "lambda": runner.CONFIG["mapper"]["expected_lambda"],
            "key_space": runner.CONFIG["mapper"]["expected_key_space"],
        },
        "generation_attention": "sdpa",
        "models_resident": models_resident,
        "socket": str(SOCKET),
        "allocated_bytes": int(torch.cuda.memory_allocated()) if models_resident else 0,
        "reserved_bytes": int(torch.cuda.memory_reserved()) if models_resident else 0,
        "free_bytes": int(torch.cuda.mem_get_info()[0]) if models_resident else None,
        **(extra or {}),
    }
    runner.write_json(RESIDENT_STATE, value)


def serve(source, receiver, mapper, tokenizer) -> None:
    SOCKET.parent.mkdir(parents=True, exist_ok=True)
    SOCKET.unlink(missing_ok=True)
    server = __import__("socket").socket(__import__("socket").AF_UNIX, __import__("socket").SOCK_STREAM)
    server.bind(str(SOCKET))
    server.listen(8)
    print(f"Stage 27N worker listening on {SOCKET}", flush=True)
    while True:
        connection, _ = server.accept()
        with connection:
            try:
                request = json.loads(connection.makefile("r", encoding="utf-8").readline())
                command = request.get("command", "health")
                if command == "health":
                    response = {
                        "status": "ok",
                        "pid": os.getpid(),
                        "architecture": "S -> Q -> D -> Assistant",
                        "sender_devices": runner.parameter_devices(source),
                        "receiver_devices": runner.parameter_devices(receiver),
                        "mapper_devices": sorted({str(w.device) for w in mapper.W_K}),
                        "allocated_bytes": int(torch.cuda.memory_allocated()),
                        "free_bytes": int(torch.cuda.mem_get_info()[0]),
                    }
                elif command == "generate":
                    case = request["case"]
                    max_new = int(request.get("max_new_tokens", 512))
                    communication = request.get("communication", "KV")
                    if communication == "Text":
                        output_ids, truncated, reason, audit = runner.text_generate(
                            receiver, tokenizer, case, max_new
                        )
                    elif communication == "KV":
                        output_ids, truncated, reason, audit = runner.new_kv_generate(
                            source, receiver, mapper, tokenizer, case, max_new
                        )
                    else:
                        raise ValueError(communication)
                    response = {
                        "status": "ok",
                        "output_token_ids": output_ids,
                        "output": tokenizer.decode(output_ids, skip_special_tokens=True),
                        "truncated": bool(truncated),
                        "stop_reason": reason,
                        "audit": audit,
                    }
                else:
                    raise ValueError(f"unknown command: {command}")
            except Exception as error:
                response = {"status": "error", "error": repr(error)}
            connection.sendall(
                (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
            )


def main() -> None:
    physical_gpu = os.environ.get("STAGE27N_PHYSICAL_GPU")
    if physical_gpu is None:
        raise RuntimeError("STAGE27N_PHYSICAL_GPU is required")
    torch.cuda.set_device(0)
    write_resident("loading", False)
    min_free_mib = int(os.environ.get("STAGE27N_HOLD_MIN_FREE_MIB", "28000"))
    while True:
        while torch.cuda.mem_get_info()[0] < min_free_mib * 1024 * 1024:
            write_resident("waiting_for_gpu_memory", False)
            time.sleep(30)
        try:
            source, receiver, mapper = runner.load_bundle("sdpa")
            break
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            write_resident("hold_load_oom_retry", False, {"last_error": repr(error)})
            print(
                f"Stage 27N hold load OOM; retrying after GPU memory is released: {error}",
                flush=True,
            )
            time.sleep(30)
    tokenizer = runner.load_tokenizer(
        runner.CONFIG["models"]["sender"], local_files_only=True
    )
    write_resident("generation_completed_holding", True)
    serve(source, receiver, mapper, tokenizer)


if __name__ == "__main__":
    main()
