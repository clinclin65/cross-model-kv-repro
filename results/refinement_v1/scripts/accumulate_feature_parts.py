import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from kvtransfer.hf import ModelSpec
from kvtransfer.ridge import MomentAccumulator


ROOT = Path(__file__).parent
CACHE_ROOT = Path(os.environ.get(
    "CACHE_ROOT", "/tmp/缓存/cross_model_kv_repro"))


def clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def specs(config, seq_len, stride, n_seqs):
    src = ModelSpec(
        config["source_model"], 36, 8, 128, 1_000_000.0, 1.0)
    tgt = ModelSpec(
        config["target_model"], 36, 8, 128, 1_000_000.0, 1.0)
    return src, tgt


def save_parts(accumulator, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = {
        "n": torch.tensor(accumulator.n),
        "shift_x": accumulator.shift_x,
        "shift_y": accumulator.shift_y,
        "sum_x": accumulator.sum_x,
        "sum_y": accumulator.sum_y,
        "gram": accumulator.gram,
        "cross": accumulator.cross,
        "yy": accumulator.yy,
    }
    for name, tensor in fields.items():
        cpu_tensor = tensor.detach().cpu().contiguous()
        save_file({name: cpu_tensor}, str(output_dir / f"{name}.safetensors"))
        del cpu_tensor
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=CACHE_ROOT / "kv/full500/features",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CACHE_ROOT / "stats/full500",
    )
    parser.add_argument("--num-sequences", type=int, default=500)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    src, tgt = specs(
        config,
        1024,
        int(config["calibration"]["stride"]),
        args.num_sequences,
    )
    p = src.n_layers * src.kv_width
    q = tgt.n_layers * tgt.kv_width
    device = torch.device(config["device"])
    peaks = {}
    timings = {}
    for kind in ("K", "V"):
        start = time.perf_counter()
        accumulator = MomentAccumulator(
            p, q, device=device, dtype=torch.float32)
        for index in range(args.num_sequences):
            x = torch.load(
                args.feature_dir / kind / f"{index:03d}_source.pt",
                weights_only=True,
            ).to(device, dtype=torch.float32)
            y = torch.load(
                args.feature_dir / kind / f"{index:03d}_target.pt",
                weights_only=True,
            ).to(device, dtype=torch.float32)
            accumulator.update(x, y)
            del x, y
            if (index + 1) % 50 == 0:
                print(
                    f"[{kind}] accumulated {index + 1}/{args.num_sequences}",
                    flush=True,
                )
        save_start = time.perf_counter()
        save_parts(accumulator, args.output_dir / kind)
        timings[kind] = {
            "accumulate_seconds": save_start - start,
            "save_seconds": time.perf_counter() - save_start,
        }
        peaks[kind] = torch.cuda.max_memory_allocated() / 1024 ** 3
        del accumulator
        clear_cuda()
        torch.cuda.reset_peak_memory_stats()
    meta = {
        "source": src.to_dict(),
        "target": tgt.to_dict(),
        "num_sequences": args.num_sequences,
        "seq_len": 1024,
        "stride": int(config["calibration"]["stride"]),
        "timings": timings,
        "peak_gpu_gib": peaks,
    }
    (args.output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
