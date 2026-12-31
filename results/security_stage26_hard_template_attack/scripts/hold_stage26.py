#!/home/clin/.conda/envs/kv_repro/bin/python
"""Load Stage 26 models/Mapper once and keep them resident without inference."""

from __future__ import annotations

import gc
import importlib.util
import os
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_stage26.py"

spec = importlib.util.spec_from_file_location("stage26_runner", RUNNER)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot import {RUNNER}")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def main() -> None:
    physical_gpu = os.environ.get("STAGE26_PHYSICAL_GPU")
    gpu_uuid = os.environ.get("STAGE26_GPU_UUID")
    if physical_gpu is None or gpu_uuid is None:
        raise RuntimeError("STAGE26_PHYSICAL_GPU and STAGE26_GPU_UUID are required")

    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    runner.state({
        "phase": "holding_loading_models",
        "physical_gpu": int(physical_gpu),
        "gpu_uuid": gpu_uuid,
        "models_resident": False,
    })

    while True:
        try:
            target, source, mapper = runner.load_bundle()
            break
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            runner.wait_for_gpu_headroom("holding-model-load")

    before = {
        "sender": runner.parameter_fingerprint(source),
        "receiver": runner.parameter_fingerprint(target),
        "mapper_config": {
            "k": mapper.k,
            "lambda": mapper.lam,
            "key_space": mapper.key_space,
        },
    }
    runner.state({
        "phase": "generation_completed_holding",
        "pass": True,
        "models_resident": True,
        "physical_gpu": int(physical_gpu),
        "gpu_uuid": gpu_uuid,
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
        "parameter_fingerprint": before,
    })
    print("Stage 26 hold worker ready; models and Mapper remain resident", flush=True)

    while True:
        time.sleep(30)
        runner.state({
            "phase": "generation_completed_holding",
            "pass": True,
            "models_resident": True,
            "physical_gpu": int(physical_gpu),
            "gpu_uuid": gpu_uuid,
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "free_bytes": int(torch.cuda.mem_get_info()[0]),
        })


if __name__ == "__main__":
    main()
