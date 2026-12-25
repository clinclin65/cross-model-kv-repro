#!/home/clin/.conda/envs/kv_repro/bin/python
"""Load and indefinitely hold the Stage 17 Qwen3-8B + Qwen3-4B + M3 stack."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path("/home/clin/代码复现/cross_model_kv_repro")
sys.path.insert(0, str(PROJECT / "repos/kvtransfer/src"))

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
from kvtransfer.hf import load_model
from kvtransfer.mapper import Mapper


STATE = Path("/tmp/缓存/cross_model_kv_repro/stage17/holder_state.json")


def write(value):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temp = STATE.with_name(f".{STATE.name}.{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                **value,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temp, STATE)


def main():
    write({"phase": "loading", "models_resident": False})
    torch.cuda.set_device(0)
    receiver = load_model(
        "/mnt/Data/multi-agent/Qwen/Qwen3-8B",
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    sender = load_model(
        "/mnt/Data/multi-agent/Qwen/Qwen3-4B",
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    mapper = Mapper.load(
        PROJECT / "runs/mapper_k8_n500",
        device=torch.device("cuda:0"),
        dtype=torch.bfloat16,
    )
    if (mapper.k, mapper.lam, mapper.key_space) != (8, 0.01, "content"):
        raise AssertionError((mapper.k, mapper.lam, mapper.key_space))
    write(
        {
            "phase": "completed_holding",
            "models_resident": True,
            "physical_gpu_from_visible_env": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "free_bytes": int(torch.cuda.mem_get_info()[0]),
        }
    )
    print("Stage 17 model stack resident", flush=True)
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
