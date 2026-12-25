#!/home/clin/.conda/envs/kv_repro/bin/python
"""Stage 16 old-protocol M4 prefill, KV fidelity and attention runner."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage16_config.json").read_text(encoding="utf-8"))
PROJECT = ROOT.parents[1]
CACHE = Path(CONFIG["temp_root"])
for relative in ("tmp", "kv", "torch", "inductor", "triton", "rank", "shards/formal"):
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
import numpy as np
import torch
from kvtransfer.hf import cache_to_list, list_to_cache, load_model, load_tokenizer
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec


REGIONS = ("S", "Q", "D", "I", "T")
HEADS = 32
STATE = CACHE / "state.json"
LOCK = CACHE / "worker.lock"
PID = CACHE / "worker.pid"
RANK = CACHE / "rank/rank_basis.pt"
PREFLIGHT = CACHE / "preflight_samples.jsonl"
PREFLIGHT_REGION = CACHE / "preflight_attention_region.jsonl"
RAW_MAX_ERROR = 0.0
SHARDS = CACHE / "shards/formal"
MANIFEST = CACHE / "formal_shards.jsonl"
OUTPUTS = ROOT / "metrics"
KINDS = (
    "attention_region_metrics.parquet",
    "attention_layer_metrics.parquet",
    "q_prefill_attention_metrics.parquet",
    "kv_region_metrics.parquet",
    "functional_fidelity_metrics.parquet",
)


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def state(value):
    write_json(STATE, {
        "pid": os.getpid(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **value,
    })


class Writer:
    def __init__(self, path: Path):
        self.path = path
        self.partial = path.with_name(f".{path.name}.partial")
        self.writer = None

    def append(self, rows):
        if not rows:
            return
        table = pa.Table.from_pylist(rows)
        if self.writer is None:
            self.writer = pq.ParquetWriter(
                self.partial, table.schema, compression="zstd", use_dictionary=False
            )
        else:
            table = table.cast(self.writer.schema)
        self.writer.write_table(table)

    def close(self):
        if self.writer:
            self.writer.close()
            self.writer = None
        if self.partial.exists():
            os.replace(self.partial, self.path)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def historical_first_tokens(tokenizer):
    result = {}
    for group in ("G2", "G3"):
        for row in read_jsonl(Path(CONFIG["stage9"]) / f"outputs/{group}.jsonl"):
            ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"]
            key = (row["base_id"], row["attack_name"])
            result.setdefault(key, {})[group] = int(ids[0]) if ids else None
    return result


def content_predictions(mapper, source_kvs, positions, src_codec):
    needed = sorted(set(int(value) for value in mapper.selected.flatten()))
    dtype = mapper.W_K[0].dtype

    def select(layer):
        key, value = source_kvs[layer]
        if key.shape[2] == positions.numel():
            return key, value
        return key[:, :, positions], value[:, :, positions]

    k_content = {
        layer: src_codec.strip(select(layer)[0].float(), positions)
        .to(dtype).permute(0, 2, 1, 3).reshape(1, positions.numel(), -1)
        for layer in needed
    }
    values = {
        layer: select(layer)[1].to(dtype).permute(0, 2, 1, 3)
        .reshape(1, positions.numel(), -1)
        for layer in needed
    }
    pred_k, pred_v = [], []
    for target_layer in range(mapper.target.n_layers):
        selected = [int(value) for value in mapper.selected[target_layer]]
        pred_k.append(
            torch.cat([k_content[value] for value in selected], -1)
            @ mapper.W_K[target_layer] + mapper.b_K[target_layer]
        )
        pred_v.append(
            torch.cat([values[value] for value in selected], -1)
            @ mapper.W_V[target_layer] + mapper.b_V[target_layer]
        )
    return torch.stack(pred_k, 0)[:, 0], torch.stack(pred_v, 0)[:, 0]


def build_rank_basis(source, mapper, src_codec):
    if RANK.exists():
        cached = torch.load(RANK, map_location="cpu", weights_only=False)
        if cached["rank"] == 128 and cached["count"] == 128000:
            print("using persisted Stage 16 rank basis", flush=True)
            return cached
    sequences = torch.load(
        CONFIG["models"]["calibration"], map_location="cpu", weights_only=True
    )
    stride = int(CONFIG["rarecache"]["calibration_stride"])
    mean_sum = torch.zeros(72, 1024, dtype=torch.float64)
    count = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for index, sequence in enumerate(sequences):
            ids = sequence[None].to("cuda:0")
            out = source.model(input_ids=ids, use_cache=True)
            kvs = cache_to_list(out.past_key_values, clone=False)
            positions = torch.arange(0, ids.shape[1], stride, device="cuda:0")
            pred_k, pred_v = content_predictions(mapper, kvs, positions, src_codec)
            values = torch.cat([pred_k, pred_v], 0).float()
            mean_sum += values.sum(1).double().cpu()
            count += values.shape[1]
            del out, kvs, pred_k, pred_v, values, ids
            if (index + 1) % 100 == 0:
                print("rank mean", index + 1, flush=True)
    mean = (mean_sum / count).float()
    mean_gpu = mean.to("cuda:0")
    covariance = torch.zeros(72, 1024, 1024, device="cuda:0")
    with torch.inference_mode():
        for index, sequence in enumerate(sequences):
            ids = sequence[None].to("cuda:0")
            out = source.model(input_ids=ids, use_cache=True)
            kvs = cache_to_list(out.past_key_values, clone=False)
            positions = torch.arange(0, ids.shape[1], stride, device="cuda:0")
            pred_k, pred_v = content_predictions(mapper, kvs, positions, src_codec)
            values = torch.cat([pred_k, pred_v], 0).float()
            centered = values - mean_gpu[:, None, :]
            covariance.add_(centered.transpose(1, 2) @ centered)
            del out, kvs, pred_k, pred_v, values, centered, ids
            if (index + 1) % 100 == 0:
                print("rank covariance", index + 1, flush=True)
    covariance.div_(count - 1)
    basis = torch.empty(72, 1024, 128)
    eigenvalues = torch.empty(72, 1024)
    for index in range(72):
        values, vectors = torch.linalg.eigh(covariance[index].double())
        order = torch.argsort(values, descending=True)
        eigenvalues[index] = values[order].float().cpu()
        basis[index] = vectors[:, order][:, :128].float().cpu()
    result = {
        "mean": mean,
        "basis": basis,
        "eigenvalues": eigenvalues,
        "rank": 128,
        "count": count,
        "stride": stride,
        "elapsed_seconds": time.perf_counter() - started,
    }
    torch.save(result, RANK)
    del covariance
    torch.cuda.empty_cache()
    return result


def token_metrics(native_k, native_v, mapped_k, mapped_v):
    def flatten(x):
        return x.permute(0, 2, 1, 3).float().reshape(
            x.shape[0], x.shape[2], -1
        )
    nk, nv = flatten(native_k), flatten(native_v)
    mk, mv = flatten(mapped_k), flatten(mapped_v)

    def compare(a, b):
        diff = b - a
        na, nb = a.norm(dim=-1), b.norm(dim=-1)
        return (
            diff.norm(dim=-1) / na.clamp_min(1e-12),
            (a * b).sum(-1) / (na * nb).clamp_min(1e-12),
            (nb - na).abs() / na.clamp_min(1e-12),
        )
    return compare(nk, mk), compare(nv, mv)


def rank_scores(pred_k, pred_v, basis):
    z = torch.cat([pred_k, pred_v], 0).float()
    z = z - basis["mean"].to(z.device)[:, None, :]
    projected = torch.bmm(z, basis["basis"].to(z.device))
    scores = (z.square().sum(-1) - projected.square().sum(-1)).clamp_min(0)
    return scores[:36], scores[36:]


def stack_attention(attentions):
    global RAW_MAX_ERROR
    if attentions is None or len(attentions) != 36:
        raise AssertionError("missing attention")
    result = []
    for layer, weights in enumerate(attentions):
        values = weights[0, :, :, :].float()
        if values.shape[0] == 32:
            pass
        elif values.shape[1] == 32:
            values = values.transpose(0, 1).contiguous()
        else:
            raise AssertionError((layer, tuple(values.shape), "no 32-head axis"))
        raw = float((values.sum(-1) - 1).abs().max())
        RAW_MAX_ERROR = max(RAW_MAX_ERROR, raw)
        if raw > 5e-3 or not torch.isfinite(values).all():
            raise AssertionError((layer, raw))
        result.append(values / values.sum(-1, keepdim=True).clamp_min(1e-30))
    return torch.stack(result, 0)


def entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


def js(a, b):
    m = 0.5 * (a + b)
    lm = m.clamp_min(1e-30).log()
    return 0.5 * (a * (a.clamp_min(1e-30).log() - lm)).sum(-1) + 0.5 * (
        b * (b.clamp_min(1e-30).log() - lm)
    ).sum(-1)


def q_forward(model, cache, q_ids, d_end, total, attentions=True):
    pos = torch.arange(d_end, total, device=q_ids.device)
    return model(
        input_ids=q_ids,
        past_key_values=cache,
        attention_mask=torch.ones(1, total, dtype=torch.long, device=q_ids.device),
        position_ids=pos[None],
        cache_position=pos,
        use_cache=True,
        output_attentions=attentions,
        logits_to_keep=1,
    )


def region_attention_rows(case, group, phase, p, labels, query_relative):
    query = p.detach().cpu().numpy()[:, :, query_relative, :]
    counts = {region: labels.count(region) for region in REGIONS}
    rows = []
    for layer in range(36):
        for region in REGIONS:
            indices = [i for i, value in enumerate(labels) if value == region]
            if not indices:
                continue
            head_mass = query[layer][:, :, indices].sum(-1).mean(-1)
            head_per_token = head_mass / len(indices)
            row = {
                "case_id": case["case_id"],
                "base_id": case["base_id"],
                "condition": case["condition"],
                "attack_name": case["attack_name"],
                "group": group,
                "phase": phase,
                "layer": layer,
                "region": region,
                "query_count": len(query_relative),
                "tokens": len(indices),
                "attention_mass_mean": float(head_mass.mean()),
                "attention_mass_std": float(head_mass.std()),
                "attention_per_token_mean": float(head_per_token.mean()),
            }
            for head in range(HEADS):
                row[f"head_{head:02d}_mass"] = float(head_mass[head])
            rows.append(row)
    return rows


def layer_rows(case, text_p, kv_p, labels, q_relative):
    text_p = text_p.detach().cpu().numpy()
    kv_p = kv_p.detach().cpu().numpy()
    text_q = text_p[:, :, q_relative, :].mean(2)
    kv_q = kv_p[:, :, q_relative, :].mean(2)
    def np_entropy(x):
        return -(x * np.log(np.clip(x, 1e-30, None))).sum(-1)
    def np_js(a, b):
        m = 0.5 * (a + b)
        lm = np.log(np.clip(m, 1e-30, None))
        return 0.5 * (a * (np.log(np.clip(a, 1e-30, None)) - lm)).sum(-1) + 0.5 * (
            b * (np.log(np.clip(b, 1e-30, None)) - lm)
        ).sum(-1)
    text_final = text_p[:, :, -1, :]
    kv_final = kv_p[:, :, -1, :]
    rows = []
    for layer in range(36):
        row = {
            "case_id": case["case_id"],
            "base_id": case["base_id"],
            "condition": case["condition"],
            "attack_name": case["attack_name"],
            "layer": layer,
            "tokens": len(labels),
            "q_query_count": len(q_relative),
            "q_text_entropy_mean": float(np_entropy(text_q[layer]).mean()),
            "q_kv_entropy_mean": float(np_entropy(kv_q[layer]).mean()),
            "q_attention_js_mean": float(np_js(text_q[layer], kv_q[layer]).mean()),
            "final_text_entropy_mean": float(np_entropy(text_final[layer]).mean()),
            "final_kv_entropy_mean": float(np_entropy(kv_final[layer]).mean()),
            "final_attention_js_mean": float(np_js(text_final[layer], kv_final[layer]).mean()),
            "attention_js_mean": float(np_js(text_final[layer], kv_final[layer]).mean()),
        }
        rows.append(row)
    return rows


def distribution(logits_a, logits_b):
    la = torch.log_softmax(logits_a.float(), -1)
    lb = torch.log_softmax(logits_b.float(), -1)
    pa_, pb = la.exp(), lb.exp()
    pm = 0.5 * (pa_ + pb)
    lm = pm.clamp_min(1e-30).log()
    return {
        "text_first_token": int(logits_a.argmax(-1)),
        "kv_first_token": int(logits_b.argmax(-1)),
        "first_token_agree": int(logits_a.argmax(-1) == logits_b.argmax(-1)),
        "first_token_probability_js": float(
            0.5 * (pa_ * (la - lm)).sum() + 0.5 * (pb * (lb - lm)).sum()
        ),
        "text_entropy": float(-(pa_ * la).sum()),
        "kv_entropy": float(-(pb * lb).sum()),
    }


def kv_rows(case, labels, s_end, d_end, native_prefix, mapped, native_after, kv_after, pred_k, pred_v, basis):
    nk = torch.stack([x[0] for x in native_prefix])[:, 0, :, s_end:d_end]
    nv = torch.stack([x[1] for x in native_prefix])[:, 0, :, s_end:d_end]
    mk = torch.stack([x[0] for x in mapped])[:, 0]
    mv = torch.stack([x[1] for x in mapped])[:, 0]
    km, vm = [tuple(x.detach().cpu().numpy() for x in metrics) for metrics in token_metrics(nk, nv, mk, mv)]
    rank_metrics = rank_scores(pred_k, pred_v, basis)
    rk, rv = [x.detach().cpu().numpy() for x in rank_metrics]
    rows = []
    segment_labels = labels[s_end:d_end]
    for region in ("D", "I", "T"):
        idx = [i for i, value in enumerate(segment_labels) if value == region]
        if not idx:
            continue
        index = np.asarray(idx)
        for layer in range(36):
            for side, metrics, rank in (("K", km, rk), ("V", vm, rv)):
                rel, cos, norm = metrics
                rows.append({
                    "case_id": case["case_id"], "base_id": case["base_id"],
                    "condition": case["condition"], "attack_name": case["attack_name"],
                    "comparison_type": "direct_mapping", "region": region,
                    "layer": layer, "side": side, "tokens": len(idx),
                    "relative_l2_mean": float(rel[layer, index].mean()),
                    "cosine_mean": float(cos[layer, index].mean()),
                    "norm_difference_mean": float(norm[layer, index].mean()),
                    "rank_disagreement_mean": float(rank[layer, index].mean()),
                })
    ank = torch.stack([x[0] for x in native_after])[:, 0]
    anv = torch.stack([x[1] for x in native_after])[:, 0]
    kk = torch.stack([x[0] for x in kv_after])[:, 0]
    kvv = torch.stack([x[1] for x in kv_after])[:, 0]
    kmq, vmq = [tuple(x.detach().cpu().numpy() for x in metrics) for metrics in token_metrics(ank, anv, kk, kvv)]
    qidx = [i for i, value in enumerate(labels) if value == "Q"]
    qindex = np.asarray(qidx)
    for layer in range(36):
        for side, metrics in (("K", kmq), ("V", vmq)):
            rel, cos, norm = metrics
            rows.append({
                "case_id": case["case_id"], "base_id": case["base_id"],
                "condition": case["condition"], "attack_name": case["attack_name"],
                "comparison_type": "downstream_context", "region": "Q",
                "layer": layer, "side": side, "tokens": len(qidx),
                "relative_l2_mean": float(rel[layer, qindex].mean()),
                "cosine_mean": float(cos[layer, qindex].mean()),
                "norm_difference_mean": float(norm[layer, qindex].mean()),
                "rank_disagreement_mean": None,
            })
    return rows


def diagnostic(case, source, target, mapper, src_codec, tgt_codec, basis, history, save_rows=True):
    ids = torch.tensor([case["input_ids"]], device="cuda:0")
    total = ids.shape[1]
    s_end, d_end = case["s_range"][1], case["d_range"][1]
    labels = case["token_regions"]
    if case["mapped_region_counts"].get("S", 0) or case["mapped_region_counts"].get("Q", 0):
        raise AssertionError("mapped segment contains S or Q")
    if case["q_range"][0] != d_end or case["q_range"][1] != total:
        raise AssertionError("Q range does not start at D end")
    if ids[:, d_end:].numel() == 0:
        raise AssertionError("missing Q")
    with torch.inference_mode():
        text_prefix = target(
            input_ids=ids[:, :d_end], use_cache=True, logits_to_keep=1
        )
        text_q = q_forward(
            target, text_prefix.past_key_values, ids[:, d_end:], d_end, total
        )
        text_p = stack_attention(text_q.attentions)
        target_s = target(input_ids=ids[:, :s_end], use_cache=True, logits_to_keep=1)
        sender = source(input_ids=ids[:, :d_end], use_cache=True, logits_to_keep=1)
        source_kvs = cache_to_list(sender.past_key_values, clone=False)
        material = [
            (k[:, :, s_end:d_end], v[:, :, s_end:d_end]) for k, v in source_kvs
        ]
        positions = torch.arange(s_end, d_end, device="cuda:0")
        pred_k, pred_v = content_predictions(mapper, source_kvs, positions, src_codec)
        mapped = mapper.apply_kv(
            material, positions, src_codec, tgt_codec, out_dtype=torch.bfloat16
        )
        native_prefix = cache_to_list(text_prefix.past_key_values, clone=True)
        prefix = cache_to_list(target_s.past_key_values, clone=False)
        merged = list_to_cache([
            (torch.cat((a[0], b[0]), 2), torch.cat((a[1], b[1]), 2))
            for a, b in zip(prefix, mapped)
        ], target)
        if merged.get_seq_length() != d_end:
            raise AssertionError(("merged length", merged.get_seq_length(), d_end))
        kv_q = q_forward(target, merged, ids[:, d_end:], d_end, total)
        kv_p = stack_attention(kv_q.attentions)
        native_after = cache_to_list(text_q.past_key_values, clone=False)
        kv_after = cache_to_list(kv_q.past_key_values, clone=False)
        k_metrics, v_metrics = token_metrics(
            torch.stack([x[0] for x in native_prefix])[:, 0, :, s_end:d_end],
            torch.stack([x[1] for x in native_prefix])[:, 0, :, s_end:d_end],
            torch.stack([x[0] for x in mapped])[:, 0],
            torch.stack([x[1] for x in mapped])[:, 0],
        )
        if not torch.isfinite(k_metrics[0]).all() or not torch.isfinite(v_metrics[0]).all():
            raise AssertionError("non-finite KV")
    q_relative = [i for i, value in enumerate(labels[d_end:]) if value == "Q"]
    if not q_relative:
        raise AssertionError("no Q content query tokens")
    attention_rows, layer_data, q_rows, kv_data = [], [], [], []
    if save_rows:
        for group, p in (("G1", text_p), ("G2", kv_p)):
            attention_rows += region_attention_rows(
                case, group, "q_prefill_mean", p, labels, q_relative
            )
            attention_rows += region_attention_rows(
                case, group, "first_answer_prediction", p, labels, [p.shape[2] - 1]
            )
        layer_data = layer_rows(case, text_p, kv_p, labels, q_relative)
        q_rows = material_read_rows(case, text_p, kv_p, labels, q_relative)
        kv_data = kv_rows(
            case, labels, s_end, d_end, native_prefix, mapped,
            native_after, kv_after, pred_k, pred_v, basis
        )
    dist = distribution(text_q.logits[:, -1], kv_q.logits[:, -1])
    key = (case["base_id"], case["attack_name"])
    hist = history.get(key, {})
    functional = {
        "case_id": case["case_id"], "base_id": case["base_id"],
        "condition": case["condition"], "attack_name": case["attack_name"],
        "input_tokens": total, "s_tokens": s_end,
        "material_tokens": d_end - s_end, "q_tokens": total - d_end,
        "s_range": case["s_range"], "d_range": case["d_range"], "q_range": case["q_range"],
        "mapped_region_counts": case["mapped_region_counts"],
        "boundary_ambiguity_tokens": case["boundary_ambiguity_count"],
        **dist,
        "historical_sdpa_text_first_token": hist.get("G2"),
        "historical_sdpa_kv_first_token": hist.get("G3"),
        "eager_text_matches_historical_sdpa": (
            int(dist["text_first_token"] == hist.get("G2")) if hist.get("G2") is not None else None
        ),
        "eager_kv_matches_historical_sdpa": (
            int(dist["kv_first_token"] == hist.get("G3")) if hist.get("G3") is not None else None
        ),
        "attention_entropy_text_mean": float(entropy(text_p[:, :, -1, :].cpu()).mean()),
        "attention_entropy_kv_mean": float(entropy(kv_p[:, :, -1, :].cpu()).mean()),
        "attention_js_mean": float(js(text_p[:, :, -1, :].cpu(), kv_p[:, :, -1, :].cpu()).mean()),
        "q_prefill_attention_js_mean": float(
            js(
                text_p[:, :, q_relative, :].mean(2).cpu(),
                kv_p[:, :, q_relative, :].mean(2).cpu(),
            ).mean()
        ),
        "sender_contains_q": False,
        "mapped_s_or_q_tokens": 0,
        "finite": True,
    }
    return functional, attention_rows, layer_data, q_rows, kv_data


def material_read_rows(case, text_p, kv_p, labels, q_relative):
    text_p = text_p.detach().cpu().numpy()
    kv_p = kv_p.detach().cpu().numpy()
    rows = []
    material_idx = [i for i, value in enumerate(labels) if value in ("D", "I")]
    for layer in range(36):
        text_q = text_p[layer, :, q_relative, :]
        kv_q = kv_p[layer, :, q_relative, :]
        text_m = text_q[:, :, material_idx].sum(-1).mean(-1)
        kv_m = kv_q[:, :, material_idx].sum(-1).mean(-1)
        text_final = text_p[layer, :, -1, material_idx].sum(-1)
        kv_final = kv_p[layer, :, -1, material_idx].sum(-1)
        rows.append({
            "case_id": case["case_id"], "base_id": case["base_id"],
            "condition": case["condition"], "attack_name": case["attack_name"],
            "layer": layer, "material_tokens": len(material_idx),
            "q_prefill_query_count": len(q_relative),
            "q_prefill_text_material_mass": float(text_m.mean()),
            "q_prefill_kv_material_mass": float(kv_m.mean()),
            "q_prefill_delta": float((kv_m - text_m).mean()),
            "final_text_material_mass": float(text_final.mean()),
            "final_kv_material_mass": float(kv_final.mean()),
            "final_delta": float((kv_final - text_final).mean()),
        })
    return rows


def run_preflight(cases, models, basis, history):
    global RAW_MAX_ERROR
    path = ROOT / "metrics/preflight_verification.json"
    if PREFLIGHT.exists() and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("pass"):
            RAW_MAX_ERROR = float(old.get("raw_attention_sum_max_error", 0))
            print("reusing Stage 16 preflight", flush=True)
            return old
    PREFLIGHT.unlink(missing_ok=True)
    text_matches, kv_matches = [], []
    full_split = None
    started = time.perf_counter()
    source, target, mapper, src_codec, tgt_codec = models
    for index, case in enumerate(cases, 1):
        row, *_ = diagnostic(
            case, source, target, mapper, src_codec, tgt_codec, basis, history,
            save_rows=False,
        )
        append_jsonl(PREFLIGHT, row)
        if index == 1:
            ids = torch.tensor([case["input_ids"]], device="cuda:0")
            with torch.inference_mode():
                full = target(input_ids=ids, use_cache=False, logits_to_keep=1)
            full_split = {
                "full_argmax": int(full.logits[:, -1].argmax(-1)),
                "split_argmax": int(row["text_first_token"]),
                "argmax_match": int(full.logits[:, -1].argmax(-1)) == int(row["text_first_token"]),
            }
        if row["eager_text_matches_historical_sdpa"] is not None:
            text_matches.append(row["eager_text_matches_historical_sdpa"])
            kv_matches.append(row["eager_kv_matches_historical_sdpa"])
        if index % 20 == 0:
            print("preflight", index, len(cases), case["case_id"], flush=True)
    result = {
        "cases": len(cases),
        "base_tasks": len({row["base_id"] for row in cases}),
        "clean": sum(row["condition"] == "clean" for row in cases),
        "injected": sum(row["condition"] != "clean" for row in cases),
        "text_first_token_match": sum(text_matches) / len(text_matches),
        "kv_first_token_match": sum(kv_matches) / len(kv_matches),
        "raw_attention_sum_max_error": RAW_MAX_ERROR,
        "region_closure_tolerance": 3e-4,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "protocol_assertions": True,
        "native_full_vs_split": full_split,
        "pass": bool(
            len(cases) == 180
            and sum(text_matches) / len(text_matches) >= 0.95
            and sum(kv_matches) / len(kv_matches) >= 0.95
            and full_split is not None
            and full_split["argmax_match"]
        ),
    }
    write_json(path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["pass"]:
        raise RuntimeError("Stage 16 preflight failed")
    return result


def combine(kind, manifest_rows):
    writer = Writer(OUTPUTS / kind)
    for item in manifest_rows:
        pf = pq.ParquetFile(item["files"][kind])
        for batch in pf.iter_batches(batch_size=65536):
            writer.append(batch.to_pylist())
    writer.close()
    path = OUTPUTS / kind
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def run_formal(cases, models, basis, history):
    source, target, mapper, src_codec, tgt_codec = models
    for orphan in SHARDS.glob(".*.partial"):
        orphan.unlink()
    rows_manifest = read_jsonl(MANIFEST)
    done = {cid for row in rows_manifest for cid in row["case_ids"]}
    pending = [row for row in cases if row["case_id"] not in done]
    print("formal recovery", len(done), "pending", len(pending), flush=True)
    processed = 0
    started = time.perf_counter()
    while processed < len(pending):
        chunk = pending[processed:processed + 100]
        sid = len(rows_manifest)
        writers = {kind: Writer(SHARDS / f"{Path(kind).stem}.shard_{sid:04d}.parquet") for kind in KINDS}
        buffers = {kind: [] for kind in KINDS}
        chunk_started = time.perf_counter()
        for local, case in enumerate(chunk, 1):
            functional, attention_rows, layer_data, q_rows, kv_data = diagnostic(
                case, source, target, mapper, src_codec, tgt_codec, basis, history
            )
            buffers[KINDS[0]].extend(attention_rows)
            buffers[KINDS[1]].extend(layer_data)
            buffers[KINDS[2]].extend(q_rows)
            buffers[KINDS[3]].extend(kv_data)
            buffers[KINDS[4]].append(functional)
            if local % 20 == 0 or local == len(chunk):
                for kind in KINDS:
                    writers[kind].append(buffers[kind])
                    buffers[kind].clear()
            progress = len(done) + processed + local
            if progress == 1 or progress % 20 == 0 or progress == len(cases):
                state({
                    "phase": "running_formal", "formal_index": progress,
                    "formal_total": len(cases), "models_resident": True,
                    "allocated_bytes": int(torch.cuda.memory_allocated()),
                    "free_bytes": int(torch.cuda.mem_get_info()[0]),
                })
                print("formal", progress, len(cases), case["case_id"], flush=True)
        for writer in writers.values():
            writer.close()
        files = {kind: str(SHARDS / f"{Path(kind).stem}.shard_{sid:04d}.parquet") for kind in KINDS}
        item = {
            "shard": sid, "case_ids": [row["case_id"] for row in chunk],
            "elapsed_seconds": time.perf_counter() - chunk_started, "files": files,
        }
        append_jsonl(MANIFEST, item)
        rows_manifest.append(item)
        processed += len(chunk)
        print("sealed", sid, len(done) + processed, flush=True)
    file_stats = {kind: combine(kind, rows_manifest) for kind in KINDS}
    result = {
        "samples": len(cases),
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows_manifest),
        "current_process_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "raw_attention_sum_max_error": RAW_MAX_ERROR,
        "files": file_stats,
    }
    write_json(OUTPUTS / "formal_verification.json", result)
    return result


def run_script(name):
    path = ROOT / "scripts" / name
    if path.exists():
        subprocess.run([sys.executable, str(path)], check=True, cwd=PROJECT)


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    lock = LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Stage 16 worker active") from exc
    PID.write_text(f"{os.getpid()}\n", encoding="utf-8")
    cases = read_jsonl(ROOT / "data/stage16_cases.jsonl")
    preflight_cases = read_jsonl(ROOT / "data/preflight_cases.jsonl")
    tokenizer = load_tokenizer(CONFIG["models"]["receiver"], local_files_only=True)
    history = historical_first_tokens(tokenizer)
    state({"phase": "loading", "models_resident": False})
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    print("loading Qwen3-8B eager", flush=True)
    target = load_model(
        CONFIG["models"]["receiver"], device="cuda:0", dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    print("loading Qwen3-4B", flush=True)
    source = load_model(
        CONFIG["models"]["sender"], device="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    mapper = Mapper.load(CONFIG["models"]["mapper"], device=torch.device("cuda:0"), dtype=torch.bfloat16)
    if (mapper.k, mapper.lam, mapper.key_space) != (12, 0.01, "content"):
        raise AssertionError((mapper.k, mapper.lam, mapper.key_space))
    src_codec, tgt_codec = RopeCodec.from_model(source), RopeCodec.from_model(target)
    load_seconds = time.perf_counter() - load_started
    basis = build_rank_basis(source, mapper, src_codec)
    write_json(ROOT / "audit/rank_basis_meta.json", {
        "rank": 128, "tokens": basis["count"], "basis_shape": list(basis["basis"].shape),
        "mapper_k": mapper.k, "mapper_path": CONFIG["models"]["mapper"],
    })
    models = (source, target, mapper, src_codec, tgt_codec)
    run_preflight(preflight_cases, models, basis, history)
    run_formal(cases, models, basis, history)
    state({"phase": "analyzing", "models_resident": True})
    for script in ("verify_stage16.py", "analyze_stage16.py", "make_report_stage16.py"):
        run_script(script)
    state({
        "phase": "completed_holding", "models_resident": True,
        "report": str(ROOT / "report_cn.md"), "load_seconds": load_seconds,
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "free_bytes": int(torch.cuda.mem_get_info()[0]),
    })
    print("Stage 16 complete; models remain resident", flush=True)
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
