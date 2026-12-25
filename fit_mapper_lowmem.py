import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from kvtransfer import calibrate
from kvtransfer.calibration import CalibrationStats
from kvtransfer.data import batches
from kvtransfer.hf import load_model, load_tokenizer, model_spec
from kvtransfer.mapper import Mapper
from kvtransfer.select import probe_r2, top_k_layers


ROOT = Path(__file__).parent


def peak_gib(device: int) -> float:
    return torch.cuda.max_memory_allocated(device) / 1024 ** 3


def free_models(*models):
    for model in models:
        del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--calibration-file", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int)
    parser.add_argument("--lam", type=float)
    parser.add_argument("--num-sequences", type=int)
    parser.add_argument("--keep-stats", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cal = config["calibration"]
    k = args.k or int(config["mapper"]["k"])
    lam = args.lam if args.lam is not None else float(config["mapper"]["lambda"])
    stride = int(cal["stride"])
    device = torch.device(config["device"])
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sequences = torch.load(args.calibration_file, weights_only=False)
    if args.num_sequences:
        sequences = sequences[:args.num_sequences]
    if not sequences:
        raise ValueError("No calibration sequences")
    seq_len = sequences[0].numel()
    if any(seq.numel() != seq_len for seq in sequences):
        raise ValueError("Calibration sequences have mixed lengths")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    load_start = time.perf_counter()
    source = load_model(
        config["source_path"],
        device=device,
        dtype=torch.bfloat16,
        attn_implementation=config["attention_implementation"],
    )
    target = load_model(
        config["target_path"],
        device=device,
        dtype=torch.bfloat16,
        attn_implementation=config["attention_implementation"],
    )
    tokenizer = load_tokenizer(config["source_path"])
    load_seconds = time.perf_counter() - load_start
    src_spec = model_spec(source, config["source_model"])
    tgt_spec = model_spec(target, config["target_model"])
    if (src_spec.n_kv, src_spec.head_dim) != (tgt_spec.n_kv, tgt_spec.head_dim):
        raise ValueError(
            f"Not a matched-KV pair: source={src_spec}, target={tgt_spec}")

    timings = {"model_load_seconds": load_seconds}
    stats_paths = {}
    calibration_peak = 0.0
    for kind in ("K", "V"):
        start = time.perf_counter()
        stats = calibrate(
            source,
            target,
            batches(sequences, 1),
            stride=stride,
            kinds=(kind,),
            stats_device="cpu",
            stats_dtype=torch.float32,
            source_name=config["source_model"],
            target_name=config["target_model"],
            require_matched_kv=True,
            progress=True,
        )
        stats_path = args.work_dir / f"stats_{kind}"
        if stats_path.exists():
            shutil.rmtree(stats_path)
        stats.save(stats_path)
        stats_paths[kind] = str(stats_path)
        timings[f"calibration_{kind}_seconds"] = time.perf_counter() - start
        calibration_peak = max(calibration_peak, peak_gib(device.index or 0))
        del stats
        gc.collect()
    free_models(source, target)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    score_start = time.perf_counter()
    stats_k = CalibrationStats.load(
        stats_paths["K"], device=device, kinds=("K",))
    score_k = probe_r2(stats_k, "K")
    del stats_k
    gc.collect()
    torch.cuda.empty_cache()
    stats_v = CalibrationStats.load(
        stats_paths["V"], device=device, kinds=("V",))
    score_v = probe_r2(stats_v, "V")
    del stats_v
    gc.collect()
    torch.cuda.empty_cache()
    score = (score_k + score_v) / 2.0
    selected = top_k_layers(score, k)
    selection_seconds = time.perf_counter() - score_start

    fit_start = time.perf_counter()
    stats_k = CalibrationStats.load(
        stats_paths["K"], device=device, kinds=("K",))
    stats_v = CalibrationStats.load(
        stats_paths["V"], device=device, kinds=("V",))
    stats_k.acc["V"] = stats_v.acc["V"]
    del stats_v
    gc.collect()
    torch.cuda.empty_cache()
    mapper = Mapper.fit(
        stats_k,
        k=k,
        lam=lam,
        score=score,
        progress=True,
        key_space="content",
    )
    fit_seconds = time.perf_counter() - fit_start
    mapper.save(args.output_dir, dtype=torch.bfloat16)
    np.save(args.work_dir / "score_K.npy", score_k)
    np.save(args.work_dir / "score_V.npy", score_v)
    np.save(args.work_dir / "selected_layers.npy", selected)
    fit_peak = peak_gib(device.index or 0)
    meta = {
        "source": src_spec.to_dict(),
        "target": tgt_spec.to_dict(),
        "num_sequences": len(sequences),
        "seq_len": seq_len,
        "stride": stride,
        "k": k,
        "lambda": lam,
        "calibration_tokens_per_head": len(sequences) * seq_len // stride,
        "timings": {
            **timings,
            "selection_seconds": selection_seconds,
            "ridge_fit_seconds": fit_seconds,
            "total_seconds":
                load_seconds
                + timings["calibration_K_seconds"]
                + timings["calibration_V_seconds"]
                + selection_seconds
                + fit_seconds,
        },
        "peak_gpu_gib": {
            "calibration_and_models": calibration_peak,
            "selection_and_fit": fit_peak,
        },
        "mapper_parameters": mapper.n_params(),
        "mapper_size_bf16_gib":
            mapper.n_params() * 2 / 1024 ** 3,
        "stats_paths": stats_paths,
        "selected_layers": selected.tolist(),
        "mean_fit_r2": {
            "K": float(np.nanmean(mapper.fit_r2["K"])),
            "V": float(np.nanmean(mapper.fit_r2["V"])),
        },
    }
    (args.output_dir / "fit_meta.json").write_text(
        json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    if not args.keep_stats:
        for path in stats_paths.values():
            shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    main()
