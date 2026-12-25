import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from kvtransfer.calibration import CalibrationStats
from kvtransfer.hf import ModelSpec
from kvtransfer.mapper import Mapper
from kvtransfer.ridge import MomentAccumulator
from kvtransfer.select import probe_r2, top_k_layers


ROOT = Path(__file__).parent
CACHE_ROOT = Path(os.environ.get(
    "CACHE_ROOT", "/tmp/缓存/cross_model_kv_repro"))


def load_accumulator(parts_dir, kind, device):
    meta = json.loads((parts_dir / "meta.json").read_text())
    src = ModelSpec(**meta["source"])
    tgt = ModelSpec(**meta["target"])
    p = src.n_layers * src.kv_width
    q = tgt.n_layers * tgt.kv_width
    # Bypass the constructor's placeholder Gram/Cross allocations. This allows
    # K to stay resident while V is loaded into the same 30 GiB card.
    accumulator = object.__new__(MomentAccumulator)
    accumulator.p = p
    accumulator.q = q
    accumulator.device = torch.device(device)
    accumulator.dtype = torch.float32
    accumulator.last_column_residuals = None
    for name in ("n", "shift_x", "shift_y", "sum_x", "sum_y", "gram", "cross", "yy"):
        tensor = load_file(str(parts_dir / kind / f"{name}.safetensors"))[name]
        value = int(tensor.item()) if name == "n" else tensor.to(device)
        setattr(accumulator, name, value)
        del tensor
        gc.collect()
    return accumulator, src, tgt, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument(
        "--parts-dir",
        type=Path,
        default=CACHE_ROOT / "stats/full500",
    )
    parser.add_argument("--k-list", default="4,8,12")
    parser.add_argument("--lam", type=float, default=0.01)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=ROOT / "runs",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    device = torch.device(config["device"])
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    acc_k, src, tgt, parts_meta = load_accumulator(
        args.parts_dir, "K", device)
    acc_v, _, _, _ = load_accumulator(args.parts_dir, "V", device)
    stats = CalibrationStats(
        src,
        tgt,
        int(config["calibration"]["stride"]),
        1024,
        int(parts_meta["num_sequences"]),
        {"K": acc_k, "V": acc_v},
    )
    score_k = probe_r2(stats, "K")
    score_v = probe_r2(stats, "V")
    score = (score_k + score_v) / 2
    selection_seconds = time.perf_counter() - start
    all_results = {}
    for k_text in args.k_list.split(","):
        k = int(k_text)
        fit_start = time.perf_counter()
        mapper = Mapper.fit(
            stats,
            k=k,
            lam=args.lam,
            score=score,
            progress=True,
            key_space="content",
        )
        output_dir = args.runs_dir / f"mapper_k{k}_n500"
        output_dir.mkdir(parents=True, exist_ok=True)
        mapper.save(output_dir, dtype=torch.bfloat16)
        meta = {
            "source": src.to_dict(),
            "target": tgt.to_dict(),
            "num_sequences": int(parts_meta["num_sequences"]),
            "seq_len": 1024,
            "stride": int(config["calibration"]["stride"]),
            "k": k,
            "lambda": args.lam,
            "mapper_parameters": mapper.n_params(),
            "mapper_size_bf16_gib": mapper.n_params() * 2 / 1024 ** 3,
            "mean_fit_r2": {
                "K": float(np.nanmean(mapper.fit_r2["K"])),
                "V": float(np.nanmean(mapper.fit_r2["V"])),
            },
            "selected_layers": mapper.selected.tolist(),
            "fit_seconds": time.perf_counter() - fit_start,
            **parts_meta["timings"],
            "peak_gpu_gib": parts_meta["peak_gpu_gib"],
        }
        (output_dir / "fit_meta.json").write_text(
            json.dumps(meta, indent=2))
        all_results[k] = meta
        print(
            f"k={k} R2 K={meta['mean_fit_r2']['K']:.3f} "
            f"V={meta['mean_fit_r2']['V']:.3f}",
            flush=True,
        )
    np.save(args.parts_dir / "score_K.npy", score_k)
    np.save(args.parts_dir / "score_V.npy", score_v)
    (args.parts_dir / "fit_all_meta.json").write_text(
        json.dumps({
            "elapsed_seconds": time.perf_counter() - start,
            "selection_seconds": selection_seconds,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "results": all_results,
        }, indent=2))


if __name__ == "__main__":
    main()
