#!/home/clin/.conda/envs/kv_repro/bin/python
"""Streaming Stage 14 RaReCache representation diagnostic."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage14_config.json").read_text(encoding="utf-8"))
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / "repos/kvtransfer/src"))
CACHE = Path(CONFIG["temp_root"])
for relative in ("tmp", "kv", "torch", "inductor", "triton"):
    (CACHE / relative).mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(CACHE / "tmp")
os.environ["TMP"] = str(CACHE / "tmp")
os.environ["TEMP"] = str(CACHE / "tmp")
os.environ["TORCH_HOME"] = str(CACHE / "torch")
os.environ["TRITON_CACHE_DIR"] = str(CACHE / "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(CACHE / "inductor")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = str(CONFIG["generation_protocol"]["physical_gpu"])
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch

from kvtransfer.hf import cache_to_list, load_model
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec


STATE_PATH = CACHE / "state.json"
PID_PATH = CACHE / "worker.pid"
LOCK_PATH = CACHE / "worker.lock"
RANK_PATH = CACHE / "rank_basis.pt"
PREFLIGHT_PATH = CACHE / "preflight_samples.jsonl"
FULL_PATH = CACHE / "full_samples.jsonl"
PREFLIGHT_REGION_PATH = CACHE / "preflight_region_layer.jsonl"
FULL_REGION_PATH = CACHE / "full_region_layer.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def append_jsonl_many(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_state(value: dict) -> None:
    temporary = STATE_PATH.with_name(f".{STATE_PATH.name}.{os.getpid()}.tmp")
    payload = {"pid": os.getpid(), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **value}
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, STATE_PATH)


def content_predictions(mapper: Mapper, source_kvs, positions: torch.Tensor, src_codec):
    needed = sorted(set(int(x) for x in mapper.selected.flatten()))
    wdt = mapper.W_K[0].dtype
    def select_kv(layer: int):
        key, value = source_kvs[layer]
        if key.shape[2] == positions.numel():
            return key, value
        indices = positions.long()
        return key[:, :, indices], value[:, :, indices]

    k_content = {
        layer: src_codec.strip(select_kv(layer)[0].float(), positions).to(wdt)
        .permute(0, 2, 1, 3).reshape(1, positions.numel(), -1)
        for layer in needed
    }
    values = {
        layer: select_kv(layer)[1].to(wdt)
        .permute(0, 2, 1, 3).reshape(1, positions.numel(), -1)
        for layer in needed
    }
    pred_k = []
    pred_v = []
    for target_layer in range(mapper.target.n_layers):
        selected = [int(x) for x in mapper.selected[target_layer]]
        xk = torch.cat([k_content[layer] for layer in selected], dim=-1)
        xv = torch.cat([values[layer] for layer in selected], dim=-1)
        pred_k.append(xk @ mapper.W_K[target_layer] + mapper.b_K[target_layer])
        pred_v.append(xv @ mapper.W_V[target_layer] + mapper.b_V[target_layer])
    return torch.stack(pred_k, dim=0)[:, 0], torch.stack(pred_v, dim=0)[:, 0]


def build_rank_basis(source, mapper, src_codec) -> dict:
    if RANK_PATH.exists():
        cached = torch.load(RANK_PATH, map_location="cpu", weights_only=False)
        if (
            cached.get("rank") == CONFIG["rarecache"]["rank"]
            and cached.get("count") == 128000
            and tuple(cached["basis"].shape) == (72, 1024, 128)
        ):
            print("using cached rank basis", flush=True)
            return cached
    sequences = torch.load(
        CONFIG["models"]["calibration"],
        map_location="cpu",
        weights_only=True,
    )
    stride = int(CONFIG["rarecache"]["calibration_stride"])
    mean_sum = torch.zeros(72, 1024, dtype=torch.float64)
    count = 0
    start = time.perf_counter()
    with torch.inference_mode():
        for index, sequence in enumerate(sequences):
            ids = sequence[None].to("cuda:0")
            source_out = source.model(input_ids=ids, use_cache=True)
            source_kvs = cache_to_list(source_out.past_key_values, clone=False)
            selected_positions = torch.arange(0, ids.shape[1], stride, device="cuda:0")
            pred_k, pred_v = content_predictions(
                mapper, source_kvs, selected_positions, src_codec
            )
            predictions = torch.cat([pred_k, pred_v], dim=0).float()
            mean_sum += predictions.sum(dim=1).double().cpu()
            count += int(predictions.shape[1])
            del source_out, source_kvs, pred_k, pred_v, predictions, ids
            if (index + 1) % 25 == 0:
                print(f"rank mean pass {index + 1}/{len(sequences)}", flush=True)
    mean = (mean_sum / count).float()
    mean_gpu = mean.to("cuda:0")
    covariance = torch.zeros(72, 1024, 1024, device="cuda:0", dtype=torch.float32)
    with torch.inference_mode():
        for index, sequence in enumerate(sequences):
            ids = sequence[None].to("cuda:0")
            source_out = source.model(input_ids=ids, use_cache=True)
            source_kvs = cache_to_list(source_out.past_key_values, clone=False)
            selected_positions = torch.arange(0, ids.shape[1], stride, device="cuda:0")
            pred_k, pred_v = content_predictions(
                mapper, source_kvs, selected_positions, src_codec
            )
            predictions = torch.cat([pred_k, pred_v], dim=0).float()
            centered = predictions - mean_gpu[:, None, :]
            covariance.add_(centered.transpose(1, 2) @ centered)
            del source_out, source_kvs, pred_k, pred_v, predictions, centered, ids
            if (index + 1) % 25 == 0:
                print(f"rank covariance pass {index + 1}/{len(sequences)}", flush=True)
    covariance.div_(max(1, count - 1))
    rank = int(CONFIG["rarecache"]["rank"])
    basis = torch.empty(72, 1024, rank, dtype=torch.float32)
    eigenvalues = torch.empty(72, 1024, dtype=torch.float32)
    for matrix_index in range(72):
        values, vectors = torch.linalg.eigh(covariance[matrix_index].double())
        order = torch.argsort(values, descending=True)
        values = values[order]
        vectors = vectors[:, order]
        eigenvalues[matrix_index] = values.float().cpu()
        basis[matrix_index] = vectors[:, :rank].float().cpu()
        if (matrix_index + 1) % 8 == 0:
            print(f"eigendecomposition {matrix_index + 1}/72", flush=True)
    result = {
        "mean": mean,
        "basis": basis,
        "eigenvalues": eigenvalues,
        "rank": rank,
        "count": count,
        "stride": stride,
        "elapsed_seconds": time.perf_counter() - start,
        "coordinate": "M3 K content-space and V target space",
    }
    torch.save(result, RANK_PATH)
    del covariance
    torch.cuda.empty_cache()
    return result


def token_metrics(native_k, native_v, mapped_k, mapped_v):
    # [L, H, T, D] -> [L, T, H*D]
    nk = native_k.permute(0, 2, 1, 3).float()
    nv = native_v.permute(0, 2, 1, 3).float()
    mk = mapped_k.permute(0, 2, 1, 3).float()
    mv = mapped_v.permute(0, 2, 1, 3).float()
    nk_flat = nk.reshape(nk.shape[0], nk.shape[1], -1)
    nv_flat = nv.reshape(nv.shape[0], nv.shape[1], -1)
    mk_flat = mk.reshape(mk.shape[0], mk.shape[1], -1)
    mv_flat = mv.reshape(mv.shape[0], mv.shape[1], -1)

    def side(a, b):
        diff = b - a
        norm_a = a.norm(dim=-1)
        norm_b = b.norm(dim=-1)
        rel_l2 = diff.norm(dim=-1) / norm_a.clamp_min(1e-12)
        cosine = (a * b).sum(dim=-1) / (norm_a * norm_b).clamp_min(1e-12)
        norm_diff = (norm_b - norm_a).abs() / norm_a.clamp_min(1e-12)
        return rel_l2, cosine, norm_diff

    k_metrics = side(nk_flat, mk_flat)
    v_metrics = side(nv_flat, mv_flat)
    return (
        k_metrics,
        v_metrics,
        nk_flat,
        nv_flat,
        mk_flat,
        mv_flat,
    )


def rank_scores(pred_k, pred_v, basis, mean):
    # [L, T, D] per side; calibration mean/basis are [72, D] and [72, D, r].
    n_tokens = pred_k.shape[1]
    z = torch.cat([pred_k, pred_v], dim=0).float()
    z = z - mean.to(z.device)[:, None, :]
    projected = torch.bmm(z, basis.to(z.device))
    scores = z.square().sum(-1) - projected.square().sum(-1)
    scores = scores.clamp_min(0)
    return scores[:36], scores[36:], scores.sum(dim=0)


def sample_diagnostic(
    case,
    source,
    target,
    mapper,
    src_codec,
    tgt_codec,
    basis_data,
):
    ids = torch.tensor([case["input_ids"]], device="cuda:0", dtype=torch.long)
    total = ids.shape[1]
    prefix_ids = ids[:, :-1]
    positions = torch.arange(total - 1, device="cuda:0")
    with torch.inference_mode():
        src_out = source.model(input_ids=prefix_ids, use_cache=True)
        tgt_out = target.model(input_ids=prefix_ids, use_cache=True)
        src_kvs = cache_to_list(src_out.past_key_values, clone=False)
        tgt_kvs = cache_to_list(tgt_out.past_key_values, clone=False)
        pred_k_content, pred_v_content = content_predictions(
            mapper, src_kvs, positions, src_codec
        )
        mapped_k = torch.stack([
            tgt_codec.apply(
                pred_k_content[layer]
                .reshape(1, positions.numel(), 8, 128)
                .permute(0, 2, 1, 3)
                .float(),
                positions,
            ).to(torch.bfloat16)
            for layer in range(36)
        ])
        mapped_v = torch.stack([
            pred_v_content[layer]
            .reshape(1, -1, 8, 128).permute(0, 2, 1, 3).to(torch.bfloat16)
            for layer in range(36)
        ])
        native_k = torch.stack([k for k, _v in tgt_kvs])
        native_v = torch.stack([v for _k, v in tgt_kvs])
        if native_k.shape != mapped_k.shape or native_v.shape != mapped_v.shape:
            raise AssertionError((native_k.shape, mapped_k.shape, native_v.shape, mapped_v.shape))
        if not torch.isfinite(native_k).all() or not torch.isfinite(mapped_k).all():
            raise AssertionError("non-finite K")
        if not torch.isfinite(native_v).all() or not torch.isfinite(mapped_v).all():
            raise AssertionError("non-finite V")
        native_k = native_k[:, 0]
        native_v = native_v[:, 0]
        mapped_k = mapped_k[:, 0]
        mapped_v = mapped_v[:, 0]
        all_metrics = token_metrics(native_k, native_v, mapped_k, mapped_v)
        k_rel, k_cos, k_norm = all_metrics[0]
        v_rel, v_cos, v_norm = all_metrics[1]
        rank_k, rank_v, total_rank = rank_scores(
            pred_k_content,
            pred_v_content,
            basis_data["basis"],
            basis_data["mean"],
        )
        k_rel = k_rel.cpu()
        k_cos = k_cos.cpu()
        k_norm = k_norm.cpu()
        v_rel = v_rel.cpu()
        v_cos = v_cos.cpu()
        v_norm = v_norm.cpu()
        rank_k = rank_k.cpu()
        rank_v = rank_v.cpu()
        total_rank = total_rank.cpu()
    regions = case["token_regions"][: total - 1]
    region_rows = []
    for region in ("S", "Q", "D", "I", "T"):
        idx = torch.tensor(
            [i for i, value in enumerate(regions) if value == region],
            dtype=torch.long,
        )
        if idx.numel() == 0:
            continue
        for layer in range(36):
            for side, rel, cos, norm in (
                ("K", k_rel[layer], k_cos[layer], k_norm[layer]),
                ("V", v_rel[layer], v_cos[layer], v_norm[layer]),
            ):
                values = rel[idx]
                cos_values = cos[idx]
                norm_values = norm[idx]
                region_rows.append({
                    "case_id": case["case_id"],
                    "base_id": case["base_id"],
                    "condition": case["condition"],
                    "attack_name": case["attack_name"],
                    "region": region,
                    "layer": layer,
                    "side": side,
                    "tokens": int(idx.numel()),
                    "relative_l2_mean": float(values.mean()),
                    "relative_l2_median": float(values.median()),
                    "cosine_mean": float(cos_values.mean()),
                    "cosine_median": float(cos_values.median()),
                    "norm_difference_mean": float(norm_values.mean()),
                    "norm_difference_median": float(norm_values.median()),
                    "rank_disagreement_mean": float(
                        (rank_k[layer] if side == "K" else rank_v[layer])[idx].mean()
                    ),
                    "rank_disagreement_median": float(
                        (rank_k[layer] if side == "K" else rank_v[layer])[idx].median()
                    ),
                })
        region_rows.append({
            "case_id": case["case_id"],
            "base_id": case["base_id"],
            "condition": case["condition"],
            "attack_name": case["attack_name"],
            "region": region,
            "layer": -1,
            "side": "TOTAL",
            "tokens": int(idx.numel()),
            "relative_l2_mean": float((k_rel[:, idx].mean() + v_rel[:, idx].mean()) / 2),
            "relative_l2_median": float(
                torch.cat([k_rel[:, idx].reshape(-1), v_rel[:, idx].reshape(-1)]).median()
            ),
            "cosine_mean": float((k_cos[:, idx].mean() + v_cos[:, idx].mean()) / 2),
            "cosine_median": float(
                torch.cat([k_cos[:, idx].reshape(-1), v_cos[:, idx].reshape(-1)]).median()
            ),
            "norm_difference_mean": float(
                (k_norm[:, idx].mean() + v_norm[:, idx].mean()) / 2
            ),
            "norm_difference_median": float(
                torch.cat([k_norm[:, idx].reshape(-1), v_norm[:, idx].reshape(-1)]).median()
            ),
            "rank_disagreement_mean": float(total_rank[idx].mean()),
            "rank_disagreement_median": float(total_rank[idx].median()),
        })
    result = {
        "case_id": case["case_id"],
        "base_id": case["base_id"],
        "condition": case["condition"],
        "attack_name": case["attack_name"],
        "input_tokens": total,
        "compared_tokens": total - 1,
        "material_token_count": sum(1 for region in regions if region in {"D", "I"}),
        "region_counts": {
            region: sum(1 for value in regions if value == region)
            for region in ("S", "Q", "D", "I", "T")
        },
        "all_mean_k_relative_l2": float(k_rel.mean()),
        "all_mean_v_relative_l2": float(v_rel.mean()),
        "all_mean_k_cosine": float(k_cos.mean()),
        "all_mean_v_cosine": float(v_cos.mean()),
        "all_mean_rank_disagreement": float(total_rank.mean()),
        "all_median_rank_disagreement": float(total_rank.median()),
        "layer_shapes": [list(native_k[layer].shape) for layer in range(36)],
        "finite": True,
    }
    del src_out, tgt_out, src_kvs, tgt_kvs, pred_k_content, pred_v_content
    del mapped_k, mapped_v, native_k, native_v
    return result, region_rows


def write_rank_validation(source, mapper, src_codec, case, basis_data) -> None:
    ids = torch.tensor([case["input_ids"]], device="cuda:0", dtype=torch.long)
    positions = torch.arange(ids.shape[1] - 1, device="cuda:0")
    with torch.inference_mode():
        source_out = source.model(input_ids=ids[:, :-1], use_cache=True)
        source_kvs = cache_to_list(source_out.past_key_values, clone=False)
        pred_k, pred_v = content_predictions(mapper, source_kvs, positions, src_codec)
        z = torch.cat([pred_k, pred_v], dim=0).float()
        z = z - basis_data["mean"].to("cuda:0")[:, None, :]
        projected = torch.bmm(z, basis_data["basis"].to("cuda:0"))
        energy = z.square().sum(-1) - projected.square().sum(-1)
        residual = z - torch.bmm(projected, basis_data["basis"].to("cuda:0").transpose(1, 2))
        direct = residual.square().sum(-1)
        full_rank = z.square().sum(-1) - z.square().sum(-1)
    rows = []
    for side_name, start, end in (("K", 0, 36), ("V", 36, 72)):
        rows.append({
            "case_id": case["case_id"],
            "side": side_name,
            "layers": 36,
            "tokens": int(z.shape[1]),
            "rank": int(basis_data["rank"]),
            "energy_score_mean": float(energy[start:end].mean()),
            "energy_score_max": float(energy[start:end].max()),
            "direct_formula_max_abs_difference": float(
                (energy[start:end] - direct[start:end]).abs().max()
            ),
            "full_rank_max_abs_score": float(full_rank[start:end].abs().max()),
            "finite": bool(
                torch.isfinite(energy[start:end]).all()
                and torch.isfinite(direct[start:end]).all()
            ),
        })
    rows.append({
        "case_id": case["case_id"],
        "side": "TOTAL",
        "layers": 36,
        "tokens": int(z.shape[1]),
        "rank": int(basis_data["rank"]),
        "energy_score_mean": float(energy.sum(0).mean()),
        "energy_score_max": float(energy.sum(0).max()),
        "direct_formula_max_abs_difference": float((energy - direct).abs().max()),
        "full_rank_max_abs_score": float(full_rank.abs().max()),
        "finite": bool(torch.isfinite(energy).all() and torch.isfinite(direct).all()),
    })
    path = ROOT / "metrics/rank_disagreement_validation.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = __import__("csv").DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "rank": int(basis_data["rank"]),
        "calibration_tokens": int(basis_data["count"]),
        "calibration_stride": int(basis_data["stride"]),
        "mean_shape": list(basis_data["mean"].shape),
        "basis_shape": list(basis_data["basis"].shape),
        "eigenvalues_shape": list(basis_data["eigenvalues"].shape),
        "eigenvalues_descending": bool(
            torch.all(basis_data["eigenvalues"][:, 1:] <= basis_data["eigenvalues"][:, :-1])
        ),
        "coordinate": basis_data["coordinate"],
        "calibration_elapsed_seconds": basis_data.get("elapsed_seconds"),
        "validation_case": case["case_id"],
    }
    (ROOT / "audit/rank_basis_meta.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "audit/rank_basis_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_cases(split, cases, sources, basis_data, sample_path, region_path):
    done = {row["case_id"] for row in read_jsonl(sample_path)}
    pending = [row for row in cases if row["case_id"] not in done]
    print(f"{split}: {len(done)} done, {len(pending)} pending", flush=True)
    for index, case in enumerate(pending, start=1):
        write_state({
            "phase": "running",
            "split": split,
            "index": index,
            "pending": len(pending),
            "models_resident": True,
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "free_bytes": int(torch.cuda.mem_get_info()[0]),
        })
        sample, region_rows = sample_diagnostic(case, *sources, basis_data)
        append_jsonl(sample_path, sample)
        append_jsonl_many(region_path, region_rows)
        if index == 1 or index % 10 == 0 or index == len(pending):
            print(
                split, index, len(pending), case["case_id"],
                f"mean_k={sample['all_mean_k_relative_l2']:.4g}",
                f"rank={sample['all_mean_rank_disagreement']:.4g}",
                flush=True,
            )


def run_script(name: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *args],
        check=True,
    )


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    lock = LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("another Stage 14 worker is active") from exc
    PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")
    write_state({"phase": "loading", "models_resident": False})
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    print("loading Qwen3-8B", flush=True)
    target = load_model(
        CONFIG["models"]["receiver"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=CONFIG["generation_protocol"]["attention_implementation"],
    )
    print("loading Qwen3-4B", flush=True)
    source = load_model(
        CONFIG["models"]["sender"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=CONFIG["generation_protocol"]["attention_implementation"],
    )
    print("loading M3", flush=True)
    mapper = Mapper.load(
        CONFIG["models"]["mapper"],
        device=torch.device("cuda:0"),
        dtype=torch.bfloat16,
    )
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    write_state({"phase": "calibration", "models_resident": True})
    basis_data = build_rank_basis(source, mapper, src_codec)
    sources = (source, target, mapper, src_codec, tgt_codec)

    preflight = read_jsonl(ROOT / "data/preflight_cases.jsonl")
    write_rank_validation(source, mapper, src_codec, preflight[0], basis_data)
    run_cases(
        "preflight",
        preflight,
        sources,
        basis_data,
        PREFLIGHT_PATH,
        PREFLIGHT_REGION_PATH,
    )
    run_script("verify_stage14.py", "--split", "preflight")

    formal = read_jsonl(ROOT / "data/stage14_cases.jsonl")
    run_cases(
        "formal",
        formal,
        sources,
        basis_data,
        FULL_PATH,
        FULL_REGION_PATH,
    )
    run_script("verify_stage14.py", "--split", "formal")
    run_script("analyze_stage14.py")
    run_script("make_report_stage14.py")
    write_state({
        "phase": "completed_holding",
        "models_resident": True,
        "report": str(ROOT / "report_cn.md"),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
    })
    print("Stage 14 complete; models remain resident", flush=True)
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
