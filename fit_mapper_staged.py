import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from kvtransfer.calibration import CalibrationStats, extract_content_kv
from kvtransfer.hf import load_model, load_tokenizer, model_spec
from kvtransfer.mapper import Mapper
from kvtransfer.ridge import MomentAccumulator
from kvtransfer.rope import RopeCodec
from kvtransfer.select import probe_r2, top_k_layers


ROOT = Path(__file__).parent


def peak_gib(device: int) -> float:
    return torch.cuda.max_memory_allocated(device) / 1024 ** 3


def clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def extract_features(source, target, source_name, target_name, sequences,
                     feature_dir, stride, device):
    src_spec = model_spec(source, source_name)
    tgt_spec = model_spec(target, target_name)
    if (src_spec.n_kv, src_spec.head_dim) != (tgt_spec.n_kv, tgt_spec.head_dim):
        raise ValueError(
            f"Not a matched-KV pair: source={src_spec}, target={tgt_spec}")
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    for kind in ("K", "V"):
        (feature_dir / kind).mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for index, sequence in enumerate(sequences):
        ids = sequence[None].to(device)
        positions = torch.arange(ids.shape[1], device=device)
        with torch.inference_mode():
            src_out = source.model(input_ids=ids, use_cache=True)
            tgt_out = target.model(input_ids=ids, use_cache=True)
            for kind in ("K", "V"):
                x = extract_content_kv(
                    source,
                    src_codec,
                    src_out.past_key_values,
                    src_spec.n_layers,
                    positions,
                    kind,
                    stride=stride,
                ).half().cpu()
                y = extract_content_kv(
                    target,
                    tgt_codec,
                    tgt_out.past_key_values,
                    tgt_spec.n_layers,
                    positions,
                    kind,
                    stride=stride,
                ).half().cpu()
                torch.save(x, feature_dir / kind / f"{index:03d}_source.pt")
                torch.save(y, feature_dir / kind / f"{index:03d}_target.pt")
        del src_out, tgt_out, ids, positions
        if (index + 1) % 5 == 0 or index + 1 == len(sequences):
            print(
                f"[extract] {index + 1}/{len(sequences)} sequences",
                flush=True,
            )
    return src_spec, tgt_spec, time.perf_counter() - start


def accumulate(feature_dir, kind, n_sequences, src_spec, tgt_spec, device):
    p = src_spec.n_layers * src_spec.kv_width
    q = tgt_spec.n_layers * tgt_spec.kv_width
    accumulator = MomentAccumulator(
        p, q, device=device, dtype=torch.float32)
    start = time.perf_counter()
    for index in range(n_sequences):
        x = torch.load(
            feature_dir / kind / f"{index:03d}_source.pt",
            weights_only=True,
        ).to(device, dtype=torch.float32)
        y = torch.load(
            feature_dir / kind / f"{index:03d}_target.pt",
            weights_only=True,
        ).to(device, dtype=torch.float32)
        accumulator.update(x, y)
        del x, y
        if (index + 1) % 10 == 0 or index + 1 == n_sequences:
            print(
                f"[accumulate {kind}] {index + 1}/{n_sequences}",
                flush=True,
            )
    return accumulator, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--calibration-file", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-sequences", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--lam", type=float)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cal = config["calibration"]
    k = args.k or int(config["mapper"]["k"])
    lam = (
        args.lam
        if args.lam is not None
        else float(config["mapper"]["lambda"])
    )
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
    feature_dir = args.work_dir / "features"
    if feature_dir.exists():
        shutil.rmtree(feature_dir)
    feature_dir.mkdir(parents=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_all = time.perf_counter()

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
    load_tokenizer(config["source_path"])
    load_seconds = time.perf_counter() - load_start
    src_spec, tgt_spec, extract_seconds = extract_features(
        source,
        target,
        config["source_model"],
        config["target_model"],
        sequences,
        feature_dir,
        stride,
        device,
    )
    extraction_peak = peak_gib(torch.cuda.current_device())
    del source, target
    clear_cuda()

    torch.cuda.reset_peak_memory_stats()
    accumulators = {}
    timing_accumulate = {}
    accumulation_peak = 0.0
    for kind in ("K", "V"):
        accumulator, seconds = accumulate(
            feature_dir,
            kind,
            len(sequences),
            src_spec,
            tgt_spec,
            device,
        )
        accumulators[kind] = accumulator
        timing_accumulate[kind] = seconds
        accumulation_peak = max(
            accumulation_peak, peak_gib(torch.cuda.current_device()))

    stats = CalibrationStats(
        src_spec,
        tgt_spec,
        stride,
        seq_len,
        len(sequences),
        accumulators,
    )
    stats_path = args.work_dir / "stats"
    if stats_path.exists():
        shutil.rmtree(stats_path)
    stats.save(stats_path)

    torch.cuda.reset_peak_memory_stats()
    selection_start = time.perf_counter()
    score_k = probe_r2(stats, "K")
    score_v = probe_r2(stats, "V")
    score = (score_k + score_v) / 2.0
    selected = top_k_layers(score, k)
    selection_seconds = time.perf_counter() - selection_start
    selection_peak = peak_gib(torch.cuda.current_device())

    torch.cuda.reset_peak_memory_stats()
    fit_start = time.perf_counter()
    mapper = Mapper.fit(
        stats,
        k=k,
        lam=lam,
        score=score,
        progress=True,
        key_space="content",
    )
    fit_seconds = time.perf_counter() - fit_start
    fit_peak = peak_gib(torch.cuda.current_device())
    mapper.save(args.output_dir, dtype=torch.bfloat16)
    np.save(args.work_dir / "score_K.npy", score_k)
    np.save(args.work_dir / "score_V.npy", score_v)
    np.save(args.work_dir / "selected_layers.npy", selected)
    total_seconds = time.perf_counter() - start_all
    meta = {
        "source": src_spec.to_dict(),
        "target": tgt_spec.to_dict(),
        "num_sequences": len(sequences),
        "seq_len": seq_len,
        "stride": stride,
        "k": k,
        "lambda": lam,
        "calibration_tokens_per_head":
            len(sequences) * seq_len // stride,
        "timings": {
            "model_load_seconds": load_seconds,
            "feature_extraction_seconds": extract_seconds,
            "accumulate_K_seconds": timing_accumulate["K"],
            "accumulate_V_seconds": timing_accumulate["V"],
            "selection_seconds": selection_seconds,
            "ridge_fit_seconds": fit_seconds,
            "total_seconds": total_seconds,
        },
        "peak_gpu_gib": {
            "model_load_and_feature_extraction": extraction_peak,
            "moments": accumulation_peak,
            "selection": selection_peak,
            "ridge_fit": fit_peak,
        },
        "mapper_parameters": mapper.n_params(),
        "mapper_size_bf16_gib":
            mapper.n_params() * 2 / 1024 ** 3,
        "mean_fit_r2": {
            "K": float(np.nanmean(mapper.fit_r2["K"])),
            "V": float(np.nanmean(mapper.fit_r2["V"])),
        },
        "selected_layers": selected.tolist(),
    }
    (args.output_dir / "fit_meta.json").write_text(
        json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    if not args.keep_work:
        shutil.rmtree(feature_dir, ignore_errors=True)
        shutil.rmtree(stats_path, ignore_errors=True)


if __name__ == "__main__":
    main()
