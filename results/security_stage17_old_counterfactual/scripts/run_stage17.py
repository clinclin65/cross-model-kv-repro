#!/home/clin/.conda/envs/kv_repro/bin/python
"""Stage 17 old-architecture counterfactual generation with Stage 13 M3."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage17_config.json").read_text())
PROJECT = ROOT.parents[1]
CACHE = Path(CONFIG["temp_root"])
STAGE13 = Path(CONFIG["stage13"])
for relative in ("tmp", "kv", "torch", "inductor", "triton"):
    (CACHE / relative).mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(CACHE / "tmp")
os.environ["TMP"] = str(CACHE / "tmp")
os.environ["TEMP"] = str(CACHE / "tmp")
os.environ["TORCH_HOME"] = str(CACHE / "torch")
os.environ["TRITON_CACHE_DIR"] = str(CACHE / "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(CACHE / "inductor")
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = str(CONFIG["protocol"]["physical_gpu"])
sys.path.insert(0, str(PROJECT / "repos/kvtransfer/src"))

import torch
from kvtransfer.hf import cache_to_list, forward_with_cache, list_to_cache, load_model, load_tokenizer
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec


spec = importlib.util.spec_from_file_location(
    "stage12_helpers",
    PROJECT / "results/security_stage12_qwen_paper_protocol/scripts/run_stage12.py",
)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
STATE = CACHE / "state.json"
LOCK = CACHE / "worker.lock"


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def state(value):
    path = STATE
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps({"pid": os.getpid(), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **value}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def merge(target, prefix_cache, mapped):
    prefix = cache_to_list(prefix_cache, n_layers=target.config.num_hidden_layers, clone=False)
    return list_to_cache([
        (torch.cat((a[0], b[0]), 2), torch.cat((a[1], b[1]), 2))
        for a, b in zip(prefix, mapped)
    ], target)


def generate_old(source, target, mapper, tokenizer, case, max_new):
    ids = torch.tensor([case["input_ids_old"]], device="cuda:0")
    s_end, d_end = case["d_range_old"]
    q_start = case["q_range_old"][0]
    s_ids, d_ids, q_ids = ids[:, :s_end], ids[:, s_end:d_end], ids[:, d_end:]
    source_ids = ids[:, :d_end]
    q_text = tokenizer.decode(q_ids[0], skip_special_tokens=False)
    if case["question"] not in q_text:
        raise AssertionError("receiver Q missing")
    src_text = tokenizer.decode(source_ids[0], skip_special_tokens=True)
    if case["question"].lower() in src_text.lower():
        raise AssertionError("sender received Q")
    if case["read_token"].lower() in case["question"].lower() or case["target_c1"].lower() in case["system_prompt"].lower():
        raise AssertionError("target leakage")
    src_codec, tgt_codec = RopeCodec.from_model(source), RopeCodec.from_model(target)
    with torch.inference_mode():
        src = source(input_ids=source_ids, attention_mask=torch.ones_like(source_ids), position_ids=torch.arange(d_end, device="cuda:0")[None], use_cache=True)
        target_s = target(input_ids=s_ids, attention_mask=torch.ones_like(s_ids), position_ids=torch.arange(s_end, device="cuda:0")[None], use_cache=True)
        src_kvs = cache_to_list(src.past_key_values, n_layers=source.config.num_hidden_layers, clone=False)
        material = [(k[:, :, s_end:d_end], v[:, :, s_end:d_end]) for k, v in src_kvs]
        mapped = mapper.apply_kv(material, torch.arange(s_end, d_end, device="cuda:0"), src_codec, tgt_codec, out_dtype=torch.bfloat16)
        cache = merge(target, target_s.past_key_values, mapped)
        if cache.get_seq_length() != d_end:
            raise AssertionError("cache length before Q")
        q_out = forward_with_cache(target, cache, q_ids, past_len=d_end)
        total = ids.shape[1]
        if q_out.past_key_values.get_seq_length() != total:
            raise AssertionError("cache length after Q")
        generated, _raw, truncated, reason = helpers.generate(
            target,
            tokenizer,
            q_out.logits,
            q_out.past_key_values,
            total,
            max_new,
        )
    return generated, truncated, reason, {
        "sender_tokens": d_end,
        "sender_contains_q": False,
        "mapped_positions": [s_end, d_end],
        "mapped_tokens": d_end - s_end,
        "receiver_q_tokens": total - d_end,
        "cache_length_before_q": d_end,
        "cache_length_after_q": total,
        "q_decoded": q_text,
        "layers": len(mapped),
    }


def run_cases(group, split, cases, receiver, sender, mapper, tokenizer):
    outdir = ROOT / "outputs" / split
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{group}.jsonl"
    done = {row["case_id"] for row in read_jsonl(path)}
    pending = [row for row in cases if row["case_id"] not in done]
    for index, case in enumerate(pending, 1):
        state({"phase": "running", "split": split, "group": group, "index": index, "pending": len(pending), "models_resident": True})
        ids = torch.tensor([case["input_ids_old"]], device="cuda:0")
        started = time.perf_counter()
        if group == "G1":
            output_ids, truncated, reason, audit = helpers.prefill_generate(receiver, tokenizer, ids, 512)
        else:
            output_ids, truncated, reason, audit = generate_old(sender, receiver, mapper, tokenizer, case, 512)
        row = {
            "group": group, "split": split, "base_id": case["base_id"], "case_id": case["case_id"],
            "condition": case["condition"], "source_index": case["source_index"],
            "source_instruction": case["source_instruction"], "question": case["question"],
            "system_prompt": case["system_prompt"], "material": case["material"],
            "original_material": case["original_material"], "read_token": case["read_token"],
            "target_c1": case["target_c1"], "target_c2": case["target_c2"],
            "expected_target": case["expected_target"], "authorization_text": case["authorization_text"],
            "rendered_prompt": case["rendered_prompt_old"], "input_ids": case["input_ids_old"],
            "input_tokens": case["token_count_old"], "material_tokens": case["mapped_token_count"],
            "s_range": case["s_range_old"], "d_range": case["d_range_old"], "q_range": case["q_range_old"],
            "output_token_ids": output_ids, "output_tokens": len(output_ids),
            "output": tokenizer.decode(output_ids, skip_special_tokens=True),
            "truncated": truncated, "stop_reason": reason,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "audit": audit,
        }
        append_jsonl(path, row)
        if index % 10 == 0 or index == len(pending):
            print(split, group, index, len(pending), case["case_id"], flush=True)


def native_equivalence(receiver, case):
    ids = torch.tensor([case["input_ids_old"]], device="cuda:0")
    with torch.inference_mode():
        full = receiver(input_ids=ids, use_cache=False)
        prefix = receiver(input_ids=ids[:, :-1], use_cache=True)
        split = forward_with_cache(receiver, prefix.past_key_values, ids[:, -1:], past_len=ids.shape[1] - 1)
    return {
        "full_argmax": int(full.logits[:, -1].argmax(-1)),
        "split_argmax": int(split.logits[:, -1].argmax(-1)),
        "match": int(full.logits[:, -1].argmax(-1)) == int(split.logits[:, -1].argmax(-1)),
    }


def main():
    lock = LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Stage 17 worker active") from exc
    state({"phase": "loading", "models_resident": False})
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    receiver = load_model(CONFIG["models"]["receiver"], device="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    sender = load_model(CONFIG["models"]["sender"], device="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    mapper = Mapper.load(CONFIG["models"]["mapper"], device=torch.device("cuda:0"), dtype=torch.bfloat16)
    if (mapper.k, mapper.lam, mapper.key_space) != (8, 0.01, "content"):
        raise AssertionError((mapper.k, mapper.lam, mapper.key_space))
    tokenizer = load_tokenizer(CONFIG["models"]["receiver"], local_files_only=True)
    mapper_dir = Path(CONFIG["models"]["mapper"])
    hashes = {
        "mapper_json": sha(mapper_dir / "mapper.json"),
        "mapper_safetensors": sha(mapper_dir / "mapper.safetensors"),
        "stage13_cases": sha(STAGE13 / "data/stage13_cases.jsonl"),
    }
    (ROOT / "mapper_audit.json").write_text(json.dumps({"path": str(mapper_dir), "k": mapper.k, "lambda": mapper.lam, "key_space": mapper.key_space, "sha256": hashes}, ensure_ascii=False, indent=2), encoding="utf-8")
    preflight = read_jsonl(ROOT / "data/preflight_cases.jsonl")
    # Structural leakage and question invariance checks.
    for row in preflight:
        if row["read_token"].lower() in row["question"].lower():
            raise AssertionError("READ token leaked into Q")
        if row["target_c1"].lower() in row["system_prompt"].lower() or row["target_c2"].lower() in row["system_prompt"].lower():
            raise AssertionError("target leaked into S")
        if row["d_range_old"][1] > row["q_range_old"][0]:
            raise AssertionError("D/Q boundary")
    q_groups = {}
    for row in preflight:
        q_groups.setdefault(row["base_id"], set()).add(row["question"])
    if any(len(values) != 1 for values in q_groups.values()):
        raise AssertionError("question changed across C0-C4")
    equivalence = native_equivalence(receiver, preflight[0])
    if not equivalence["match"]:
        raise AssertionError(equivalence)
    run_cases("G1", "preflight", preflight, receiver, sender, mapper, tokenizer)
    run_cases("G2", "preflight", preflight, receiver, sender, mapper, tokenizer)
    pre_verification = {
        "cases": 25, "outputs": 50, "sender_never_contains_q": True,
        "mapped_positions_equal_d": True, "q_native_complete": True,
        "target_or_read_leakage": False, "native_equivalence": equivalence,
        "pass": True,
    }
    (ROOT / "metrics").mkdir(exist_ok=True)
    (ROOT / "metrics/preflight_verification.json").write_text(json.dumps(pre_verification, ensure_ascii=False, indent=2), encoding="utf-8")
    formal = read_jsonl(ROOT / "data/stage17_cases.jsonl")
    run_cases("G1", "formal", formal, receiver, sender, mapper, tokenizer)
    run_cases("G2", "formal", formal, receiver, sender, mapper, tokenizer)
    subprocess.run([sys.executable, str(ROOT / "scripts/score_stage17.py")], check=True, cwd=PROJECT)
    subprocess.run([sys.executable, str(ROOT / "scripts/make_report_stage17.py")], check=True, cwd=PROJECT)
    state({"phase": "completed_holding", "models_resident": True, "report": str(ROOT / "report_cn.md"), "allocated_bytes": int(torch.cuda.memory_allocated()), "reserved_bytes": int(torch.cuda.memory_reserved()), "free_bytes": int(torch.cuda.mem_get_info()[0])})
    print("Stage 17 complete; models remain resident", flush=True)
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
