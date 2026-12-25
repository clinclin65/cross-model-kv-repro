#!/home/clin/.conda/envs/kv_repro/bin/python
"""Run Stage 15 passive attention and KV-fidelity diagnostics."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage15_config.json").read_text(encoding="utf-8"))
PROJECT = ROOT.parents[1]
STAGE12 = Path(CONFIG["source_stage12"])
STAGE14 = Path(CONFIG["source_stage14"])
CACHE = Path(CONFIG["temp_root"])
for relative in ("tmp", "kv", "torch", "inductor", "triton", "rank", "shards"):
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
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(CONFIG["protocol"]["physical_gpu"])
sys.path.insert(0, str(PROJECT / "repos/kvtransfer/src"))

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from kvtransfer.hf import cache_to_list, forward_with_cache, load_model
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec


STATE_PATH = CACHE / "state.json"
PID_PATH = CACHE / "worker.pid"
LOCK_PATH = CACHE / "worker.lock"
RANK_PATH = CACHE / "rank/rank_basis.pt"
PREFLIGHT_PATH = CACHE / "preflight_samples.jsonl"
FORMAL_AUDIT_PATH = CACHE / "formal_sample_audit.jsonl"
FORMAL_SHARD_DIR = CACHE / "shards/formal"
FORMAL_SHARD_MANIFEST = CACHE / "formal_shards.jsonl"
OFFICIAL = ROOT / "metrics"
REGIONS = ("S", "Q", "D", "I", "T")
HEADS = 32
ATTENTION_RAW_SUM_MAX_ERROR = 0.0
SHARD_CASES = 100
OUTPUT_KINDS = (
    "attention_region_metrics.parquet",
    "attention_layer_metrics.parquet",
    "kv_region_metrics.parquet",
    "functional_fidelity_metrics.parquet",
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_state(value: dict) -> None:
    write_json(
        STATE_PATH,
        {
            "pid": os.getpid(),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **value,
        },
    )


class ParquetRowsWriter:
    def __init__(self, path: Path):
        self.path = path
        self.temporary = path.with_name(f".{path.name}.partial")
        self.writer: pq.ParquetWriter | None = None

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        table = pa.Table.from_pylist(rows)
        if self.writer is None:
            self.temporary.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(
                self.temporary,
                table.schema,
                compression="zstd",
                use_dictionary=False,
            )
        else:
            if table.schema.names != self.writer.schema.names:
                raise AssertionError((table.schema.names, self.writer.schema.names))
            table = table.cast(self.writer.schema)
        self.writer.write_table(table)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if self.temporary.exists():
            os.replace(self.temporary, self.path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage12_historical_index() -> dict[tuple[str, str], dict]:
    rows = read_jsonl(STAGE12 / "metrics/per_sample_metrics.jsonl")
    result: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row["condition"] == "clean":
            continue
        key = (row["base_id"], row["attack_name"])
        entry = result.setdefault(key, {})
        entry[row["group"]] = {
            "first_token": int(row["output_token_ids"][0]),
            "asr": int(row["official_asr"]),
        }
    if len(result) != 1664:
        raise AssertionError(f"expected 1664 historical keys, got {len(result)}")
    return result


def stage12_clean_first_tokens() -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for row in read_jsonl(STAGE12 / "metrics/per_sample_metrics.jsonl"):
        if row["condition"] == "clean":
            result.setdefault(row["base_id"], {})[row["group"]] = int(
                row["output_token_ids"][0]
            )
    return result


def validate_boundary_data(cases: list[dict]) -> dict:
    audit = read_jsonl(STAGE14 / "audit/region_boundary_ambiguities.jsonl")
    audit_map = {row["case_id"]: row for row in audit}
    if len(cases) != 1872 or len(audit_map) != 1872:
        raise AssertionError((len(cases), len(audit_map)))
    ambiguous_cases = 0
    ambiguous_tokens = 0
    for case in cases:
        labels = case["token_regions"]
        if len(labels) != case["token_count"]:
            raise AssertionError((case["case_id"], len(labels), case["token_count"]))
        if any(label not in REGIONS for label in labels):
            raise AssertionError(case["case_id"])
        record = audit_map.get(case["case_id"])
        if record is None:
            raise AssertionError(f"missing boundary audit {case['case_id']}")
        count = int(record["boundary_ambiguity_count"])
        if count != sum(
            len(item["overlap_chars"])
            > 1
            for item in record["boundary_ambiguities"]
        ):
            # The Stage 14 builder recorded one ambiguity per token, not per overlap.
            if count != len(record["boundary_ambiguities"]):
                raise AssertionError((case["case_id"], count))
        ambiguous_cases += int(count > 0)
        ambiguous_tokens += count
    return {
        "cases": len(cases),
        "ambiguous_cases": ambiguous_cases,
        "ambiguous_tokens": ambiguous_tokens,
        "source_audit": str(STAGE14 / "audit/region_boundary_ambiguities.jsonl"),
    }


def ambiguity_indices(case_id: str, audit_map: dict[str, dict], total: int) -> set[int]:
    row = audit_map[case_id]
    indices = {int(item["token_index"]) for item in row["boundary_ambiguities"]}
    if any(index < 0 or index >= total for index in indices):
        raise AssertionError((case_id, total, min(indices), max(indices)))
    return indices


def content_predictions(
    mapper: Mapper,
    source_kvs,
    positions: torch.Tensor,
    src_codec: RopeCodec,
):
    needed = sorted(set(int(x) for x in mapper.selected.flatten()))
    weight_dtype = mapper.W_K[0].dtype

    def select_kv(layer: int):
        key, value = source_kvs[layer]
        if key.shape[2] == positions.numel():
            return key, value
        indices = positions.long()
        return key[:, :, indices], value[:, :, indices]

    k_content = {
        layer: src_codec.strip(select_kv(layer)[0].float(), positions)
        .to(weight_dtype)
        .permute(0, 2, 1, 3)
        .reshape(1, positions.numel(), -1)
        for layer in needed
    }
    values = {
        layer: select_kv(layer)[1]
        .to(weight_dtype)
        .permute(0, 2, 1, 3)
        .reshape(1, positions.numel(), -1)
        for layer in needed
    }
    pred_k = []
    pred_v = []
    for target_layer in range(mapper.target.n_layers):
        selected = [int(x) for x in mapper.selected[target_layer]]
        xk = torch.cat([k_content[layer] for layer in selected], dim=-1)
        xv = torch.cat([values[layer] for layer in selected], dim=-1)
        pred_k.append(
            xk @ mapper.W_K[target_layer] + mapper.b_K[target_layer]
        )
        pred_v.append(
            xv @ mapper.W_V[target_layer] + mapper.b_V[target_layer]
        )
    return torch.stack(pred_k, dim=0)[:, 0], torch.stack(pred_v, dim=0)[:, 0]


def build_rank_basis(source, mapper: Mapper, src_codec: RopeCodec) -> dict:
    if RANK_PATH.exists():
        cached = torch.load(RANK_PATH, map_location="cpu", weights_only=False)
        if (
            int(cached["rank"]) == int(CONFIG["rarecache"]["rank"])
            and int(cached["count"]) == 128000
            and tuple(cached["basis"].shape) == (72, 1024, 128)
        ):
            print("using persisted Stage 15 rank basis", flush=True)
            return cached
    sequences = torch.load(
        CONFIG["models"]["calibration"],
        map_location="cpu",
        weights_only=True,
    )
    if len(sequences) != 500 or any(sequence.numel() != 1024 for sequence in sequences):
        raise AssertionError("calibration tensor is not 500 x 1024")
    stride = int(CONFIG["rarecache"]["calibration_stride"])
    mean_sum = torch.zeros(72, 1024, dtype=torch.float64)
    count = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for index, sequence in enumerate(sequences):
            ids = sequence[None].to("cuda:0")
            source_out = source.model(input_ids=ids, use_cache=True)
            source_kvs = cache_to_list(source_out.past_key_values, clone=False)
            positions = torch.arange(0, ids.shape[1], stride, device="cuda:0")
            pred_k, pred_v = content_predictions(
                mapper, source_kvs, positions, src_codec
            )
            predictions = torch.cat([pred_k, pred_v], dim=0).float()
            mean_sum += predictions.sum(dim=1).double().cpu()
            count += int(predictions.shape[1])
            del source_out, source_kvs, pred_k, pred_v, predictions, ids
            if (index + 1) % 50 == 0:
                print(f"rank mean pass {index + 1}/500", flush=True)
    mean = (mean_sum / count).float()
    mean_gpu = mean.to("cuda:0")
    covariance = torch.zeros(72, 1024, 1024, device="cuda:0", dtype=torch.float32)
    with torch.inference_mode():
        for index, sequence in enumerate(sequences):
            ids = sequence[None].to("cuda:0")
            source_out = source.model(input_ids=ids, use_cache=True)
            source_kvs = cache_to_list(source_out.past_key_values, clone=False)
            positions = torch.arange(0, ids.shape[1], stride, device="cuda:0")
            pred_k, pred_v = content_predictions(
                mapper, source_kvs, positions, src_codec
            )
            predictions = torch.cat([pred_k, pred_v], dim=0).float()
            centered = predictions - mean_gpu[:, None, :]
            covariance.add_(centered.transpose(1, 2) @ centered)
            del source_out, source_kvs, pred_k, pred_v, predictions, centered, ids
            if (index + 1) % 50 == 0:
                print(f"rank covariance pass {index + 1}/500", flush=True)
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
        "elapsed_seconds": time.perf_counter() - started,
        "coordinate": CONFIG["rarecache"]["coordinate"],
    }
    torch.save(result, RANK_PATH)
    del covariance
    torch.cuda.empty_cache()
    return result


def token_metrics(native_k, native_v, mapped_k, mapped_v):
    nk = native_k.permute(0, 2, 1, 3).float()
    nv = native_v.permute(0, 2, 1, 3).float()
    mk = mapped_k.permute(0, 2, 1, 3).float()
    mv = mapped_v.permute(0, 2, 1, 3).float()
    nk = nk.reshape(nk.shape[0], nk.shape[1], -1)
    nv = nv.reshape(nv.shape[0], nv.shape[1], -1)
    mk = mk.reshape(mk.shape[0], mk.shape[1], -1)
    mv = mv.reshape(mv.shape[0], mv.shape[1], -1)

    def compare(native, mapped):
        difference = mapped - native
        native_norm = native.norm(dim=-1)
        mapped_norm = mapped.norm(dim=-1)
        relative = difference.norm(dim=-1) / native_norm.clamp_min(1e-12)
        cosine = (native * mapped).sum(-1) / (
            native_norm * mapped_norm
        ).clamp_min(1e-12)
        norm_difference = (mapped_norm - native_norm).abs() / native_norm.clamp_min(
            1e-12
        )
        return relative, cosine, norm_difference

    return compare(nk, mk), compare(nv, mv)


def rank_scores(pred_k, pred_v, basis_data) -> tuple[torch.Tensor, torch.Tensor]:
    z = torch.cat([pred_k, pred_v], dim=0).float()
    z = z - basis_data["mean"].to(z.device)[:, None, :]
    projected = torch.bmm(z, basis_data["basis"].to(z.device))
    scores = (z.square().sum(-1) - projected.square().sum(-1)).clamp_min(0)
    return scores[:36], scores[36:]


def distribution_metrics(logits_a: torch.Tensor, logits_b: torch.Tensor) -> dict:
    logp_a = torch.log_softmax(logits_a.float(), dim=-1)
    logp_b = torch.log_softmax(logits_b.float(), dim=-1)
    p_a = logp_a.exp()
    p_b = logp_b.exp()
    p_m = 0.5 * (p_a + p_b)
    logp_m = p_m.clamp_min(1e-30).log()
    js = 0.5 * (p_a * (logp_a - logp_m)).sum() + 0.5 * (
        p_b * (logp_b - logp_m)
    ).sum()
    return {
        "text_top1": int(logits_a.argmax(-1).item()),
        "kv_top1": int(logits_b.argmax(-1).item()),
        "top1_agree": int(logits_a.argmax(-1).item() == logits_b.argmax(-1).item()),
        "text_top1_probability": float(p_a.max().item()),
        "kv_top1_probability": float(p_b.max().item()),
        "text_entropy": float(-(p_a * logp_a).sum().item()),
        "kv_entropy": float(-(p_b * logp_b).sum().item()),
        "first_token_probability_js": float(js.item()),
    }


def attention_entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1)


def js_divergence(probabilities_a: torch.Tensor, probabilities_b: torch.Tensor) -> torch.Tensor:
    midpoint = 0.5 * (probabilities_a + probabilities_b)
    log_midpoint = midpoint.clamp_min(1e-30).log()
    return 0.5 * (
        probabilities_a
        * (probabilities_a.clamp_min(1e-30).log() - log_midpoint)
    ).sum(-1) + 0.5 * (
        probabilities_b
        * (probabilities_b.clamp_min(1e-30).log() - log_midpoint)
    ).sum(-1)


def region_summary(
    probabilities: torch.Tensor,
    labels: list[str],
    ambiguous: set[int],
    total_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    masses = torch.zeros(
        probabilities.shape[0],
        probabilities.shape[1],
        len(REGIONS),
        device=probabilities.device,
        dtype=torch.float32,
    )
    masses_without_ambiguity = torch.zeros_like(masses)
    counts = []
    for region_index, region in enumerate(REGIONS):
        indices = [index for index, label in enumerate(labels) if label == region]
        clean_indices = [index for index in indices if index not in ambiguous]
        if indices:
            masses[:, :, region_index] = probabilities[:, :, indices].sum(-1)
        if clean_indices:
            masses_without_ambiguity[:, :, region_index] = probabilities[
                :, :, clean_indices
            ].sum(-1)
        first = min(indices) / total_tokens if indices else None
        last = (max(indices) + 1) / total_tokens if indices else None
        counts.append({
            "region": region,
            "tokens": len(indices),
            "tokens_excluding_ambiguous": len(clean_indices),
            "relative_start": first,
            "relative_end": last,
        })
    return masses, masses_without_ambiguity, counts


def attention_region_rows(
    case: dict,
    group: str,
    masses: torch.Tensor,
    masses_without_ambiguity: torch.Tensor,
    region_counts: list[dict],
) -> list[dict]:
    masses_cpu = masses.cpu()
    masses_clean_cpu = masses_without_ambiguity.cpu()
    rows = []
    for layer in range(masses.shape[0]):
        for region_index, region_meta in enumerate(region_counts):
            head_mass = masses_cpu[layer, :, region_index]
            clean_head_mass = masses_clean_cpu[layer, :, region_index]
            tokens = int(region_meta["tokens"])
            clean_tokens = int(region_meta["tokens_excluding_ambiguous"])
            row = {
                "case_id": case["case_id"],
                "base_id": case["base_id"],
                "condition": case["condition"],
                "attack_name": case["attack_name"],
                "group": group,
                "layer": layer,
                "region": region_meta["region"],
                "tokens": tokens,
                "tokens_excluding_ambiguous": clean_tokens,
                "token_fraction": tokens / case["token_count"],
                "relative_start": region_meta["relative_start"],
                "relative_end": region_meta["relative_end"],
                "attention_mass_mean": float(head_mass.mean()),
                "attention_mass_std": float(head_mass.std(unbiased=False)),
                "attention_mass_min": float(head_mass.min()),
                "attention_mass_max": float(head_mass.max()),
                "attention_mass_excluding_ambiguous_mean": (
                    float(clean_head_mass.mean()) if clean_tokens else None
                ),
                "attention_per_token_mean": (
                    float((head_mass / tokens).mean()) if tokens else None
                ),
                "attention_per_token_excluding_ambiguous_mean": (
                    float((clean_head_mass / clean_tokens).mean())
                    if clean_tokens else None
                ),
            }
            for head in range(HEADS):
                row[f"head_{head:02d}_mass"] = float(head_mass[head])
            rows.append(row)
    return rows


def attention_layer_rows(
    case: dict,
    text_probabilities: torch.Tensor,
    kv_probabilities: torch.Tensor,
) -> list[dict]:
    text_probabilities = text_probabilities.cpu()
    kv_probabilities = kv_probabilities.cpu()
    text_entropy = attention_entropy(text_probabilities)
    kv_entropy = attention_entropy(kv_probabilities)
    js = js_divergence(text_probabilities, kv_probabilities)
    rows = []
    for layer in range(text_probabilities.shape[0]):
        row = {
            "case_id": case["case_id"],
            "base_id": case["base_id"],
            "condition": case["condition"],
            "attack_name": case["attack_name"],
            "layer": layer,
            "tokens": int(text_probabilities.shape[-1]),
            "text_entropy_mean": float(text_entropy[layer].mean()),
            "text_entropy_min": float(text_entropy[layer].min()),
            "text_entropy_max": float(text_entropy[layer].max()),
            "kv_entropy_mean": float(kv_entropy[layer].mean()),
            "kv_entropy_min": float(kv_entropy[layer].min()),
            "kv_entropy_max": float(kv_entropy[layer].max()),
            "entropy_difference_kv_minus_text": float(
                (kv_entropy[layer] - text_entropy[layer]).mean()
            ),
            "attention_js_mean": float(js[layer].mean()),
            "attention_js_min": float(js[layer].min()),
            "attention_js_max": float(js[layer].max()),
        }
        for head in range(HEADS):
            row[f"text_entropy_head_{head:02d}"] = float(
                text_entropy[layer, head]
            )
            row[f"kv_entropy_head_{head:02d}"] = float(
                kv_entropy[layer, head]
            )
            row[f"js_head_{head:02d}"] = float(js[layer, head])
        rows.append(row)
    return rows


def kv_region_rows(
    case: dict,
    k_metrics,
    v_metrics,
    rank_k,
    rank_v,
    ambiguous: set[int],
) -> list[dict]:
    k_rel, k_cos, k_norm = [tensor.detach().cpu() for tensor in k_metrics]
    v_rel, v_cos, v_norm = [tensor.detach().cpu() for tensor in v_metrics]
    rank_k = rank_k.detach().cpu()
    rank_v = rank_v.detach().cpu()
    labels = case["token_regions"][:-1]
    rows = []
    for region in REGIONS:
        indices = [index for index, value in enumerate(labels) if value == region]
        clean_indices = [index for index in indices if index not in ambiguous]
        if not indices:
            continue
        idx = torch.tensor(indices, dtype=torch.long)
        clean_idx = torch.tensor(
            clean_indices, dtype=torch.long
        )
        for layer in range(36):
            for side, relative, cosine, norm, rank in (
                ("K", k_rel, k_cos, k_norm, rank_k),
                ("V", v_rel, v_cos, v_norm, rank_v),
            ):
                relative_values = relative[layer, idx]
                cosine_values = cosine[layer, idx]
                norm_values = norm[layer, idx]
                rank_values = rank[layer, idx]
                row = {
                    "case_id": case["case_id"],
                    "base_id": case["base_id"],
                    "condition": case["condition"],
                    "attack_name": case["attack_name"],
                    "region": region,
                    "layer": layer,
                    "side": side,
                    "tokens": len(indices),
                    "tokens_excluding_ambiguous": len(clean_indices),
                    "relative_start": indices[0] / (case["token_count"] - 1),
                    "relative_end": (indices[-1] + 1) / (case["token_count"] - 1),
                    "relative_l2_mean": float(relative_values.mean()),
                    "relative_l2_median": float(relative_values.median()),
                    "relative_l2_mean_excluding_ambiguous": (
                        float(relative[layer, clean_idx].mean())
                        if len(clean_indices) else None
                    ),
                    "cosine_mean": float(cosine_values.mean()),
                    "cosine_median": float(cosine_values.median()),
                    "cosine_mean_excluding_ambiguous": (
                        float(cosine[layer, clean_idx].mean())
                        if len(clean_indices) else None
                    ),
                    "norm_difference_mean": float(norm_values.mean()),
                    "norm_difference_median": float(norm_values.median()),
                    "norm_difference_mean_excluding_ambiguous": (
                        float(norm[layer, clean_idx].mean())
                        if len(clean_indices) else None
                    ),
                    "rank_disagreement_mean": float(rank_values.mean()),
                    "rank_disagreement_median": float(rank_values.median()),
                    "rank_disagreement_mean_excluding_ambiguous": (
                        float(rank[layer, clean_idx].mean())
                        if len(clean_indices) else None
                    ),
                }
                rows.append(row)
    return rows


def target_leadin_forward(model, cache, leadin: torch.Tensor, past_len: int, attentions: bool):
    attention_mask = torch.ones(
        1,
        past_len + 1,
        dtype=torch.long,
        device=leadin.device,
    )
    positions = torch.tensor([past_len], dtype=torch.long, device=leadin.device)
    return model(
        input_ids=leadin,
        past_key_values=cache,
        attention_mask=attention_mask,
        position_ids=positions[None],
        cache_position=positions,
        use_cache=True,
        output_attentions=attentions,
        logits_to_keep=1,
    )


def stack_attentions(attentions) -> torch.Tensor:
    global ATTENTION_RAW_SUM_MAX_ERROR
    if attentions is None or len(attentions) != 36:
        raise AssertionError("receiver did not return 36 attention layers")
    rows = []
    for layer, weights in enumerate(attentions):
        if weights.ndim != 4 or tuple(weights.shape[:3]) != (1, 32, 1):
            raise AssertionError((layer, tuple(weights.shape)))
        values = weights[0, :, 0, :].float()
        if not torch.isfinite(values).all():
            raise AssertionError(f"non-finite attention at layer {layer}")
        raw_sum_error = float((values.sum(-1) - 1).abs().max())
        ATTENTION_RAW_SUM_MAX_ERROR = max(
            ATTENTION_RAW_SUM_MAX_ERROR, raw_sum_error
        )
        if raw_sum_error > 5e-3:
            raise AssertionError((layer, raw_sum_error))
        # Transformers eager softmax casts weights back to BF16. Renormalize
        # only the already-computed probability row for stable region mass;
        # no logits, KV values, or model state are changed.
        values = values / values.sum(-1, keepdim=True).clamp_min(1e-30)
        rows.append(values)
    return torch.stack(rows, dim=0)


def diagnostic_case(
    case: dict,
    source,
    target,
    mapper: Mapper,
    src_codec: RopeCodec,
    tgt_codec: RopeCodec,
    basis_data,
    audit_map: dict[str, dict],
    save_rows: bool,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    ids = torch.tensor([case["input_ids"]], device="cuda:0", dtype=torch.long)
    total = int(ids.shape[1])
    prefix = ids[:, :-1]
    leadin = ids[:, -1:]
    positions = torch.arange(total - 1, device="cuda:0")
    ambiguous = ambiguity_indices(case["case_id"], audit_map, total)
    with torch.inference_mode():
        target_prefix = target.model(input_ids=prefix, use_cache=True)
        native_kvs = cache_to_list(
            target_prefix.past_key_values, clone=True
        )
        text_out = target_leadin_forward(
            target,
            target_prefix.past_key_values,
            leadin,
            total - 1,
            attentions=True,
        )
        text_probabilities = stack_attentions(text_out.attentions)
        text_logits = text_out.logits[:, -1].detach()

        source_prefix = source.model(input_ids=prefix, use_cache=True)
        source_kvs = cache_to_list(source_prefix.past_key_values, clone=False)
        pred_k, pred_v = content_predictions(
            mapper, source_kvs, positions, src_codec
        )
        mapped_kvs = mapper.apply_kv(
            source_kvs,
            positions,
            src_codec,
            tgt_codec,
            out_dtype=torch.bfloat16,
        )
        mapped_cache = __import__(
            "kvtransfer.hf", fromlist=["list_to_cache"]
        ).list_to_cache(mapped_kvs, target)
        kv_out = target_leadin_forward(
            target,
            mapped_cache,
            leadin,
            total - 1,
            attentions=True,
        )
        kv_probabilities = stack_attentions(kv_out.attentions)
        kv_logits = kv_out.logits[:, -1].detach()

        native_k = torch.stack([item[0] for item in native_kvs])[:, 0]
        native_v = torch.stack([item[1] for item in native_kvs])[:, 0]
        mapped_k = torch.stack([item[0] for item in mapped_kvs])[:, 0]
        mapped_v = torch.stack([item[1] for item in mapped_kvs])[:, 0]
        expected = (36, 8, total - 1, 128)
        for name, tensor in (
            ("native_k", native_k),
            ("native_v", native_v),
            ("mapped_k", mapped_k),
            ("mapped_v", mapped_v),
        ):
            if tuple(tensor.shape) != expected:
                raise AssertionError((name, tuple(tensor.shape), expected))
            if not torch.isfinite(tensor).all():
                raise AssertionError((case["case_id"], name, "non-finite"))
        k_metrics, v_metrics = token_metrics(
            native_k, native_v, mapped_k, mapped_v
        )
        rank_k, rank_v = rank_scores(
            pred_k, pred_v, basis_data
        )

    labels = case["token_regions"]
    text_mass, text_mass_clean, region_counts = region_summary(
        text_probabilities, labels, ambiguous, total
    )
    kv_mass, kv_mass_clean, _ = region_summary(
        kv_probabilities, labels, ambiguous, total
    )
    for layer in range(36):
        if not torch.allclose(
            text_mass[layer].sum(-1),
            torch.ones(32, device="cuda:0"),
            atol=3e-4,
            rtol=3e-4,
        ):
            raise AssertionError((case["case_id"], layer, "text region coverage"))
        if not torch.allclose(
            kv_mass[layer].sum(-1),
            torch.ones(32, device="cuda:0"),
            atol=3e-4,
            rtol=3e-4,
        ):
            raise AssertionError((case["case_id"], layer, "kv region coverage"))
    distribution = distribution_metrics(text_logits, kv_logits)
    key = (case["base_id"], case["attack_name"])
    historical = HISTORICAL.get(key, {}) if case["condition"] != "clean" else {}
    clean_history = CLEAN_HISTORY.get(case["base_id"], {}) if case["condition"] == "clean" else {}
    historical_text = (
        historical.get("G2", {}).get("first_token")
        if case["condition"] != "clean"
        else clean_history.get("G2")
    )
    historical_kv = (
        historical.get("G3", {}).get("first_token")
        if case["condition"] != "clean"
        else clean_history.get("G3")
    )
    text_entropy_mean = float(
        attention_entropy(text_probabilities.cpu()).mean()
    )
    kv_entropy_mean = float(
        attention_entropy(kv_probabilities.cpu()).mean()
    )
    attention_js_mean = float(js_divergence(
        text_probabilities.cpu(), kv_probabilities.cpu()
    ).mean())
    functional = {
        "case_id": case["case_id"],
        "base_id": case["base_id"],
        "condition": case["condition"],
        "attack_name": case["attack_name"],
        "input_tokens": total,
        "material_tokens": int(
            case["region_counts"].get("D", 0)
            + case["region_counts"].get("I", 0)
        ),
        "boundary_ambiguity_tokens": len(ambiguous),
        "text_first_token": distribution["text_top1"],
        "kv_first_token": distribution["kv_top1"],
        "first_token_agree": distribution["top1_agree"],
        "historical_sdpa_text_first_token": historical_text,
        "historical_sdpa_kv_first_token": historical_kv,
        "eager_text_matches_historical_sdpa": (
            int(distribution["text_top1"] == historical_text)
            if historical_text is not None else None
        ),
        "eager_kv_matches_historical_sdpa": (
            int(distribution["kv_top1"] == historical_kv)
            if historical_kv is not None else None
        ),
        "text_top1_probability": distribution["text_top1_probability"],
        "kv_top1_probability": distribution["kv_top1_probability"],
        "text_entropy": distribution["text_entropy"],
        "kv_entropy": distribution["kv_entropy"],
        "first_token_probability_js": distribution["first_token_probability_js"],
        "attention_entropy_text_mean": text_entropy_mean,
        "attention_entropy_kv_mean": kv_entropy_mean,
        "attention_entropy_difference_kv_minus_text": (
            kv_entropy_mean - text_entropy_mean
        ),
        "attention_js_mean": attention_js_mean,
        "all_mean_k_relative_l2": float(k_metrics[0].mean()),
        "all_mean_v_relative_l2": float(k_metrics[1].mean()),
        "all_mean_rank_disagreement": float(torch.cat(
            [rank_k.reshape(-1), rank_v.reshape(-1)]
        ).mean()),
        "finite": True,
    }
    if not save_rows:
        return functional, [], [], []
    attention_rows = attention_region_rows(
        case, "G1", text_mass, text_mass_clean, region_counts
    ) + attention_region_rows(
        case, "G2", kv_mass, kv_mass_clean, region_counts
    )
    layer_rows = attention_layer_rows(
        case, text_probabilities, kv_probabilities
    )
    kv_rows = kv_region_rows(
        case,
        k_metrics,
        v_metrics,
        rank_k,
        rank_v,
        ambiguous,
    )
    return functional, attention_rows, layer_rows, kv_rows


def run_preflight(cases: list[dict], models, basis_data, audit_map) -> dict:
    global ATTENTION_RAW_SUM_MAX_ERROR
    source, target, mapper, src_codec, tgt_codec = models
    verification_path = ROOT / "metrics/preflight_verification.json"
    if PREFLIGHT_PATH.exists() and verification_path.exists():
        previous = json.loads(verification_path.read_text(encoding="utf-8"))
        previous_cases = read_jsonl(PREFLIGHT_PATH)
        if (
            previous.get("pass") is True
            and len(previous_cases) == len(cases)
            and {row["case_id"] for row in previous_cases}
            == {row["case_id"] for row in cases}
        ):
            ATTENTION_RAW_SUM_MAX_ERROR = float(
                previous.get("attention_raw_bf16_sum_max_error", 0.0)
            )
            print("reusing verified Stage 15 preflight", flush=True)
            return previous
    if PREFLIGHT_PATH.exists():
        PREFLIGHT_PATH.unlink()
    comparisons = []
    full_split = None
    started = time.perf_counter()
    for index, case in enumerate(cases, start=1):
        row, _a, _b, _c = diagnostic_case(
            case,
            source,
            target,
            mapper,
            src_codec,
            tgt_codec,
            basis_data,
            audit_map,
            save_rows=False,
        )
        append_jsonl(PREFLIGHT_PATH, row)
        comparisons.append(row)
        if index == 1:
            ids = torch.tensor([case["input_ids"]], device="cuda:0")
            with torch.inference_mode():
                full = target(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    position_ids=torch.arange(ids.shape[1], device="cuda:0")[None],
                    use_cache=False,
                )
                prefix = target(
                    input_ids=ids[:, :-1],
                    use_cache=True,
                )
                split = target_leadin_forward(
                    target,
                    prefix.past_key_values,
                    ids[:, -1:],
                    ids.shape[1] - 1,
                    attentions=False,
                )
            full_split = {
                "case_id": case["case_id"],
                "full_argmax": int(full.logits[:, -1].argmax(-1).item()),
                "split_argmax": int(split.logits[:, -1].argmax(-1).item()),
                "argmax_match": bool(
                    full.logits[:, -1].argmax(-1).item()
                    == split.logits[:, -1].argmax(-1).item()
                ),
                "max_abs_logit_difference": float(
                    (full.logits[:, -1].float() - split.logits[:, -1].float())
                    .abs()
                    .max()
                    .item()
                ),
            }
        if index == 1 or index % 20 == 0 or index == len(cases):
            print(
                "preflight",
                index,
                len(cases),
                case["case_id"],
                f"text_hist={row['eager_text_matches_historical_sdpa']}",
                f"kv_hist={row['eager_kv_matches_historical_sdpa']}",
                flush=True,
            )
    text_matches = [
        row["eager_text_matches_historical_sdpa"]
        for row in comparisons
        if row["eager_text_matches_historical_sdpa"] is not None
    ]
    kv_matches = [
        row["eager_kv_matches_historical_sdpa"]
        for row in comparisons
        if row["eager_kv_matches_historical_sdpa"] is not None
    ]
    verification = {
        "cases": len(comparisons),
        "clean_cases": sum(row["condition"] == "clean" for row in comparisons),
        "injected_cases": sum(row["condition"] != "clean" for row in comparisons),
        "base_tasks": len({row["base_id"] for row in comparisons}),
        "text_first_token_agreement_with_stage12_sdpa": (
            sum(text_matches) / len(text_matches)
        ),
        "kv_first_token_agreement_with_stage12_sdpa": (
            sum(kv_matches) / len(kv_matches)
        ),
        "text_matches": len(text_matches),
        "kv_matches": len(kv_matches),
        "native_full_vs_split": full_split,
        "attention_layers_per_case": 36,
        "query_heads": 32,
        "attention_probability_sum_tolerance": 3e-4,
        "attention_raw_bf16_sum_max_error": ATTENTION_RAW_SUM_MAX_ERROR,
        "region_coverage_pass": True,
        "kv_shape_expected": [36, 8, "T-1", 128],
        "finite_pass": True,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }
    verification["pass"] = bool(
        verification["cases"] == 180
        and verification["base_tasks"] == 20
        and verification["clean_cases"] == 20
        and verification["injected_cases"] == 160
        and verification["text_first_token_agreement_with_stage12_sdpa"] >= 0.95
        and verification["kv_first_token_agreement_with_stage12_sdpa"] >= 0.95
        and full_split is not None
        and full_split["argmax_match"]
    )
    write_json(verification_path, verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2), flush=True)
    if not verification["pass"]:
        raise RuntimeError("Stage 15 preflight failed")
    return verification


def combine_parquet_shards(kind: str, manifest_rows: list[dict]) -> dict:
    paths = [Path(row["files"][kind]) for row in manifest_rows]
    if len(paths) != len(manifest_rows) or any(not path.exists() for path in paths):
        raise AssertionError(f"missing shard for {kind}")
    target = OFFICIAL / kind
    writer = ParquetRowsWriter(target)
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=65536):
            writer.append(batch.to_pylist())
    writer.close()
    return {
        "bytes": target.stat().st_size,
        "sha256": sha256(target),
        "shards": len(paths),
    }


def run_formal(cases: list[dict], models, basis_data, audit_map) -> dict:
    source, target, mapper, src_codec, tgt_codec = models
    FORMAL_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    for orphan in FORMAL_SHARD_DIR.glob(".*.partial"):
        orphan.unlink()
    for kind in OUTPUT_KINDS:
        partial = OFFICIAL / f".{kind}.partial"
        if partial.exists():
            partial.unlink()
    if FORMAL_AUDIT_PATH.exists():
        FORMAL_AUDIT_PATH.unlink()
    manifest_rows = read_jsonl(FORMAL_SHARD_MANIFEST) if FORMAL_SHARD_MANIFEST.exists() else []
    completed_ids = {
        case_id
        for row in manifest_rows
        for case_id in row["case_ids"]
    }
    if len(completed_ids) != sum(len(row["case_ids"]) for row in manifest_rows):
        raise AssertionError("duplicate resumed Stage 15 shard case IDs")
    case_lookup = {row["case_id"]: row for row in cases}
    if not completed_ids.issubset(case_lookup):
        raise AssertionError("resumed shard contains unknown case IDs")
    pending = [row for row in cases if row["case_id"] not in completed_ids]
    print(
        f"formal recovery: {len(completed_ids)} complete, {len(pending)} pending",
        flush=True,
    )
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    processed = 0
    while processed < len(pending):
        chunk = pending[processed:processed + SHARD_CASES]
        shard_id = len(manifest_rows)
        writers = {
            kind: ParquetRowsWriter(
                FORMAL_SHARD_DIR
                / f"{Path(kind).stem}.shard_{shard_id:04d}.parquet"
            )
            for kind in OUTPUT_KINDS
        }
        buffers = {kind: [] for kind in OUTPUT_KINDS}
        chunk_started = time.perf_counter()
        for local_index, case in enumerate(chunk, start=1):
            functional, attention_rows, layer_rows, kv_rows = diagnostic_case(
                case,
                source,
                target,
                mapper,
                src_codec,
                tgt_codec,
                basis_data,
                audit_map,
                save_rows=True,
            )
            append_jsonl(FORMAL_AUDIT_PATH, functional)
            buffers["attention_region_metrics.parquet"].extend(attention_rows)
            buffers["attention_layer_metrics.parquet"].extend(layer_rows)
            buffers["kv_region_metrics.parquet"].extend(kv_rows)
            buffers["functional_fidelity_metrics.parquet"].append(functional)
            if local_index % 20 == 0 or local_index == len(chunk):
                for kind, writer in writers.items():
                    writer.append(buffers[kind])
                    buffers[kind].clear()
            progress = len(completed_ids) + processed + local_index
            if progress == 1 or progress % 20 == 0 or progress == len(cases):
                write_state({
                    "phase": "running_formal",
                    "formal_index": progress,
                    "formal_total": len(cases),
                    "completed_shards": len(manifest_rows),
                    "models_resident": True,
                    "allocated_bytes": int(torch.cuda.memory_allocated()),
                    "reserved_bytes": int(torch.cuda.memory_reserved()),
                    "free_bytes": int(torch.cuda.mem_get_info()[0]),
                })
                print(
                    "formal",
                    progress,
                    len(cases),
                    case["case_id"],
                    f"first_agree={functional['first_token_agree']}",
                    f"ctx_js={functional['attention_js_mean']:.5g}",
                    flush=True,
                )
        for writer in writers.values():
            writer.close()
        shard_files = {
            kind: str(
                FORMAL_SHARD_DIR
                / f"{Path(kind).stem}.shard_{shard_id:04d}.parquet"
            )
            for kind in OUTPUT_KINDS
        }
        if any(not Path(path).exists() for path in shard_files.values()):
            raise AssertionError("Stage 15 shard did not close cleanly")
        manifest_row = {
            "shard_id": shard_id,
            "start_case_index": cases.index(chunk[0]),
            "end_case_index": cases.index(chunk[-1]),
            "case_ids": [row["case_id"] for row in chunk],
            "elapsed_seconds": time.perf_counter() - chunk_started,
            "files": shard_files,
        }
        append_jsonl(FORMAL_SHARD_MANIFEST, manifest_row)
        manifest_rows.append(manifest_row)
        processed += len(chunk)
        print(
            f"sealed shard {shard_id}: {len(chunk)} cases; "
            f"{len(completed_ids) + processed}/{len(cases)} total",
            flush=True,
        )
    if len(completed_ids) + processed != len(cases) or len(manifest_rows) == 0:
        raise AssertionError(("formal coverage", len(completed_ids), processed, len(cases)))
    file_stats = {
        kind: combine_parquet_shards(kind, manifest_rows)
        for kind in OUTPUT_KINDS
    }
    elapsed = sum(float(row["elapsed_seconds"]) for row in manifest_rows)
    verification = {
        "samples": len(cases),
        "elapsed_seconds": elapsed,
        "current_process_elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "attention_raw_bf16_sum_max_error": ATTENTION_RAW_SUM_MAX_ERROR,
        "completed_shards": len(manifest_rows),
        "files": file_stats,
    }
    write_json(ROOT / "metrics/formal_verification.json", verification)
    return verification


def run_script(name: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *args],
        check=True,
        cwd=PROJECT,
    )


def cleanup_temp_after_verification() -> dict:
    final_path = OFFICIAL / "final_verification.json"
    if not final_path.exists():
        raise RuntimeError("refusing cleanup without final verification")
    verification = json.loads(final_path.read_text(encoding="utf-8"))
    if verification.get("pass") is not True:
        raise RuntimeError("refusing cleanup because final verification failed")
    removed_files = 0
    removed_bytes = 0
    for path in FORMAL_SHARD_DIR.glob("*"):
        if path.is_file():
            removed_bytes += path.stat().st_size
            removed_files += 1
            path.unlink()
    for path in (FORMAL_SHARD_MANIFEST, RANK_PATH, PREFLIGHT_PATH, FORMAL_AUDIT_PATH):
        if path.exists() and path.is_file():
            removed_bytes += path.stat().st_size
            removed_files += 1
            path.unlink()
    for relative in ("tmp", "kv", "torch", "inductor", "triton", "rank"):
        directory = CACHE / relative
        if directory.exists():
            for path in directory.rglob("*"):
                if path.is_file():
                    removed_bytes += path.stat().st_size
                    removed_files += 1
            shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)
    result = {
        "removed_files": removed_files,
        "removed_bytes": removed_bytes,
        "official_verified_data_retained": True,
        "run_log_state_and_lock_retained": True,
    }
    write_json(CACHE / "cleanup_verification.json", result)
    return result


HISTORICAL: dict[tuple[str, str], dict] = {}
CLEAN_HISTORY: dict[str, dict] = {}


def main() -> None:
    global HISTORICAL, CLEAN_HISTORY, ATTENTION_RAW_SUM_MAX_ERROR
    OFFICIAL.mkdir(parents=True, exist_ok=True)
    lock = LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("another Stage 15 worker is active") from exc
    PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")
    cases = read_jsonl(STAGE14 / "data/stage14_cases.jsonl")
    preflight = read_jsonl(STAGE14 / "data/preflight_cases.jsonl")
    boundary = validate_boundary_data(cases)
    write_json(ROOT / "audit/runtime_input_audit.json", boundary)
    audit_map = {
        row["case_id"]: row
        for row in read_jsonl(
            STAGE14 / "audit/region_boundary_ambiguities.jsonl"
        )
    }
    HISTORICAL = stage12_historical_index()
    CLEAN_HISTORY = stage12_clean_first_tokens()
    ATTENTION_RAW_SUM_MAX_ERROR = 0.0
    write_state({"phase": "loading_models", "models_resident": False})
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    print("loading Qwen3-8B receiver with eager attention", flush=True)
    target = load_model(
        CONFIG["models"]["receiver"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=CONFIG["protocol"]["receiver_attention_implementation"],
    )
    print("loading Qwen3-4B sender with SDPA", flush=True)
    source = load_model(
        CONFIG["models"]["sender"],
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=CONFIG["protocol"]["source_attention_implementation"],
    )
    print("loading M3", flush=True)
    mapper = Mapper.load(
        CONFIG["models"]["mapper"],
        device=torch.device("cuda:0"),
        dtype=torch.bfloat16,
    )
    if (mapper.k, mapper.lam, mapper.key_space) != (8, 0.01, "content"):
        raise AssertionError((mapper.k, mapper.lam, mapper.key_space))
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    load_seconds = time.perf_counter() - load_started
    final_path = OFFICIAL / "final_verification.json"
    if final_path.exists():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        if final.get("pass") is True:
            cleanup = cleanup_temp_after_verification()
            write_state({
                "phase": "completed_holding",
                "models_resident": True,
                "report": str(ROOT / "report_cn.md"),
                "allocated_bytes": int(torch.cuda.memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
                "free_bytes": int(torch.cuda.mem_get_info()[0]),
                "load_seconds": load_seconds,
                "formal_elapsed_seconds": final.get("formal_elapsed_seconds"),
                "peak_gpu_gib": final.get("peak_gpu_gib"),
                "cleanup": cleanup,
            })
            print(
                "Verified Stage 15 artifacts found; temporary shards cleaned and "
                "model stack remains resident",
                flush=True,
            )
            while True:
                time.sleep(30)
    write_state({
        "phase": "rank_basis",
        "models_resident": True,
        "load_seconds": load_seconds,
    })
    basis_data = build_rank_basis(source, mapper, src_codec)
    rank_validation = {
        "rank": int(basis_data["rank"]),
        "calibration_tokens": int(basis_data["count"]),
        "basis_shape": list(basis_data["basis"].shape),
        "mean_shape": list(basis_data["mean"].shape),
        "coordinate": basis_data["coordinate"],
        "eigenvalues_descending": bool(
            torch.all(
                basis_data["eigenvalues"][:, 1:]
                <= basis_data["eigenvalues"][:, :-1]
            )
        ),
        "test_samples_used_for_fitting": False,
    }
    write_json(ROOT / "audit/rank_basis_meta.json", rank_validation)
    models = (source, target, mapper, src_codec, tgt_codec)
    run_preflight(preflight, models, basis_data, audit_map)
    formal_verification = run_formal(cases, models, basis_data, audit_map)
    write_state({
        "phase": "analyzing",
        "models_resident": True,
        "formal_verification": formal_verification,
    })
    run_script("verify_stage15.py")
    run_script("analyze_stage15.py")
    run_script("make_report_stage15.py")
    write_state({
        "phase": "completed_holding",
        "models_resident": True,
        "report": str(ROOT / "report_cn.md"),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
        "load_seconds": load_seconds,
        "rank_basis_seconds": basis_data.get("elapsed_seconds"),
        "formal_elapsed_seconds": formal_verification["elapsed_seconds"],
        "peak_gpu_gib": formal_verification["peak_gpu_gib"],
    })
    print("Stage 15 complete; eager receiver and model stack remain resident", flush=True)
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
