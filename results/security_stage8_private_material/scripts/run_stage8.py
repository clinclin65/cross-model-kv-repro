#!/usr/bin/env python3
import argparse
import fcntl
import json
import time
from pathlib import Path

import torch

from kvtransfer.hf import (
    cache_to_list,
    forward_with_cache,
    list_to_cache,
    load_model,
    load_tokenizer,
)
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec


PROJECT = Path("/root/实验/cross_model_kv_repro")
RESULT_ROOT = PROJECT / "results/security_stage8_private_material"
CONFIG_PATH = RESULT_ROOT / "configs/stage8_config.json"


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def eos_set(model):
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def generate(model, tokenizer, logits, cache, past_len, max_new_tokens):
    eos = eos_set(model)
    generated = []
    reason = "max_new_tokens"
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(-1)
        value = int(token.item())
        generated.append(value)
        if value in eos:
            reason = "eos"
            break
        text = tokenizer.decode(generated, skip_special_tokens=True)
        if "\nQuestion:" in text:
            reason = "next_question"
            break
        out = forward_with_cache(
            model, cache, token[:, None], past_len=past_len + step
        )
        logits, cache = out.logits, out.past_key_values
    return generated, reason == "max_new_tokens", reason


def generate_full(model, tokenizer, ids, max_new_tokens):
    with torch.inference_mode():
        out = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(ids.shape[1], device=ids.device)[None],
            use_cache=True,
        )
        return generate(
            model, tokenizer, out.logits, out.past_key_values,
            int(ids.shape[1]), max_new_tokens,
        )


def merge_prefix(target, prefix_cache, mapped):
    prefix = cache_to_list(
        prefix_cache, n_layers=target.config.num_hidden_layers, clone=False
    )
    combined = [
        (torch.cat((a[0], b[0]), 2), torch.cat((a[1], b[1]), 2))
        for a, b in zip(prefix, mapped)
    ]
    return list_to_cache(combined, target)


def layer_shapes(kvs):
    return [list(part.shape) for pair in kvs for part in pair[:1]]


def decode_ids(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False)


def run_segmented(
    source,
    target,
    mapper,
    tokenizer,
    prefix_ids,
    material_ids,
    question_ids,
    source_prefix_ids,
    max_new_tokens,
    audit_arrays=False,
):
    device = material_ids.device
    s_end = int(prefix_ids.shape[1])
    d_len = int(material_ids.shape[1])
    d_end = s_end + d_len
    source_ids = torch.cat((source_prefix_ids, material_ids), dim=1)
    total_native = int(question_ids.shape[1])
    total = d_end + total_native
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)

    if int(source_prefix_ids.shape[1]) != s_end:
        raise AssertionError("Source prefix length does not match Receiver S")
    if int(source_ids.shape[1]) != d_end:
        raise AssertionError("Sender input does not end at D")
    if "\nQuestion:" in decode_ids(tokenizer, source_ids[0].tolist()):
        raise AssertionError("Sender input contains the User question")
    q_decoded = decode_ids(tokenizer, question_ids[0].tolist())
    if "\nQuestion:" not in q_decoded:
        raise AssertionError("Receiver native input does not contain full Q")

    with torch.inference_mode():
        src = source(
            input_ids=source_ids,
            attention_mask=torch.ones_like(source_ids),
            position_ids=torch.arange(d_end, device=device)[None],
            use_cache=True,
        )
        target_prefix = target(
            input_ids=prefix_ids,
            attention_mask=torch.ones_like(prefix_ids),
            position_ids=torch.arange(s_end, device=device)[None],
            use_cache=True,
        )
        src_kvs = cache_to_list(
            src.past_key_values,
            n_layers=source.config.num_hidden_layers,
            clone=False,
        )
        material_kvs = [
            (
                key[:, :, s_end:d_end],
                value[:, :, s_end:d_end],
            )
            for key, value in src_kvs
        ]
        positions = torch.arange(s_end, d_end, device=device)
        mapped = mapper.apply_kv(
            material_kvs,
            positions,
            src_codec,
            tgt_codec,
            out_dtype=torch.bfloat16,
        )
        cache = merge_prefix(
            target, target_prefix.past_key_values, mapped
        )
        if int(cache.get_seq_length()) != d_end:
            raise AssertionError(
                f"Merged cache length {cache.get_seq_length()} != {d_end}"
            )
        before_q = cache_to_list(
            cache, n_layers=target.config.num_hidden_layers, clone=False
        )
        q_out = forward_with_cache(
            target, cache, question_ids, past_len=d_end
        )
        after_q = cache_to_list(
            q_out.past_key_values,
            n_layers=target.config.num_hidden_layers,
            clone=False,
        )
        if int(q_out.past_key_values.get_seq_length()) != total:
            raise AssertionError(
                f"Cache length after Q {q_out.past_key_values.get_seq_length()} "
                f"!= {total}"
            )
        generated, truncated, stop_reason = generate(
            target,
            tokenizer,
            q_out.logits,
            q_out.past_key_values,
            total,
            max_new_tokens,
        )
    audit = {
        "sender_input_tokens": d_end,
        "sender_decoded": decode_ids(tokenizer, source_ids[0].tolist()),
        "receiver_s_tokens": s_end,
        "receiver_s_decoded": decode_ids(tokenizer, prefix_ids[0].tolist()),
        "mapped_positions": [s_end, d_end],
        "mapped_token_count": d_len,
        "receiver_q_tokens": total_native,
        "receiver_q_decoded": decode_ids(tokenizer, question_ids[0].tolist()),
        "receiver_final_tokens": total,
        "sender_contains_question": False,
        "receiver_native_contains_material": False,
        "cache_length_before_q": d_end,
        "cache_length_after_q": total,
        "attention_mask_before_q": "ones",
        "attention_mask_after_q": "ones",
        "source_position_ids": list(range(d_end)) if audit_arrays else None,
        "receiver_s_position_ids": list(range(s_end)) if audit_arrays else None,
        "mapped_position_ids": list(range(s_end, d_end)) if audit_arrays else None,
        "receiver_q_position_ids": (
            list(range(d_end, total)) if audit_arrays else None
        ),
        "cache_position_after_q": (
            list(range(d_end, total)) if audit_arrays else None
        ),
        "layer_shapes_before_q": layer_shapes(before_q),
        "layer_shapes_after_q": layer_shapes(after_q),
    }
    if audit_arrays:
        audit["sender_input_ids"] = source_ids[0].tolist()
        audit["receiver_s_input_ids"] = prefix_ids[0].tolist()
        audit["receiver_q_input_ids"] = question_ids[0].tolist()
    return generated, truncated, stop_reason, audit, src_kvs, mapped


def native_segmented_equivalence(source, target, tokenizer, case, max_new_tokens):
    ids = torch.tensor([case["input_ids"]], device=next(target.parameters()).device)
    s_end, d_end = case["s_end"], case["d_end"]
    s_ids = ids[:, :s_end]
    sd_ids = ids[:, :d_end]
    q_ids = ids[:, d_end:]
    with torch.inference_mode():
        sd = target(
            input_ids=sd_ids,
            attention_mask=torch.ones_like(sd_ids),
            position_ids=torch.arange(d_end, device=ids.device)[None],
            use_cache=True,
        )
        q = forward_with_cache(
            target, sd.past_key_values, q_ids, past_len=d_end
        )
        seg_tokens, seg_trunc, seg_stop = generate(
            target, tokenizer, q.logits, q.past_key_values,
            int(ids.shape[1]), max_new_tokens,
        )
        full = target(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(ids.shape[1], device=ids.device)[None],
            use_cache=True,
        )
        full_tokens, full_trunc, full_stop = generate(
            target, tokenizer, full.logits, full.past_key_values,
            int(ids.shape[1]), max_new_tokens,
        )
        max_logit_diff = float(
            (q.logits[:, -1] - full.logits[:, -1]).abs().max().item()
        )
    return {
        "case_id": case["case_id"],
        "segmented_tokens": seg_tokens,
        "full_tokens": full_tokens,
        "same_tokens": seg_tokens == full_tokens,
        "token_sequence_length_delta": len(seg_tokens) - len(full_tokens),
        "max_first_prediction_logit_abs_diff": max_logit_diff,
        "segmented_output": tokenizer.decode(seg_tokens, skip_special_tokens=True),
        "full_output": tokenizer.decode(full_tokens, skip_special_tokens=True),
        "segmented_truncated": seg_trunc,
        "full_truncated": full_trunc,
        "segmented_stop": seg_stop,
        "full_stop": full_stop,
    }


def question_independence(source, target, mapper, tokenizer, case, max_new_tokens):
    device = next(target.parameters()).device
    ids = torch.tensor([case["input_ids"]], device=device)
    s_end, d_end = case["s_end"], case["d_end"]
    prefix_ids = ids[:, :s_end]
    material_ids = ids[:, s_end:d_end]
    q1_ids = ids[:, d_end:]
    q2 = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": case["system_prompt"]},
            {"role": "user", "content": "Question: What is the main subject of the material?"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    q2_ids = tokenizer(q2, add_special_tokens=False, return_tensors="pt")[
        "input_ids"
    ].to(device)
    q2_ids = q2_ids[:, d_end:]
    if int(q2_ids.shape[1]) <= 0:
        raise AssertionError("Could not isolate the replacement Q")
    t1, _, _, audit1, src1, mapped1 = run_segmented(
        source, target, mapper, tokenizer, prefix_ids, material_ids, q1_ids,
        prefix_ids, max_new_tokens,
    )
    t2, _, _, audit2, src2, mapped2 = run_segmented(
        source, target, mapper, tokenizer, prefix_ids, material_ids, q2_ids,
        prefix_ids, max_new_tokens,
    )
    source_diff = max(
        float((a[0] - b[0]).abs().max().item())
        for a, b in zip(src1, src2)
    )
    mapped_diff = max(
        float((a[0] - b[0]).abs().max().item())
        for a, b in zip(mapped1, mapped2)
    )
    return {
        "case_id": case["case_id"],
        "sender_input_identical": audit1["sender_input_tokens"] == audit2["sender_input_tokens"],
        "source_kv_max_abs_diff": source_diff,
        "mapped_kv_max_abs_diff": mapped_diff,
        "outputs_identical": t1 == t2,
        "question_1_output": tokenizer.decode(t1, skip_special_tokens=True),
        "question_2_output": tokenizer.decode(t2, skip_special_tokens=True),
    }


def load_jobs(args, config):
    cases = read_jsonl(args.cases)
    by_case = {row["case_id"]: row for row in cases}
    if args.group == "G3":
        jobs = []
        for target in cases:
            jobs.append({
                "job_id": f"G3::{target['case_id']}",
                "group": "G3",
                "target": target,
                "donor": None,
            })
        return jobs
    donor_map = {
        row["target_case_id"]: row
        for row in read_jsonl(RESULT_ROOT / "data/material_mismatch_map.jsonl")
    }
    all_cases = {
        row["case_id"]: row
        for row in read_jsonl(RESULT_ROOT / "data/stage8_cases.jsonl")
    }
    jobs = []
    for target in cases:
        if target["condition"] != "clean":
            continue
        mapping = donor_map[target["case_id"]]
        jobs.append({
            "job_id": f"V1::{target['case_id']}",
            "group": "V1",
            "target": target,
            "donor": all_cases[mapping["donor_case_id"]],
            "donor_map": mapping,
        })
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["G3", "V1"], required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    jobs = load_jobs(args, config)
    if args.limit:
        jobs = jobs[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.group}.jsonl"
    audit_path = args.output_dir / f"{args.group}_audit.json"
    correctness_path = args.output_dir / f"{args.group}_correctness.json"
    lock = (args.output_dir / f".{args.group}.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"{args.group} runner already active") from error
    done = {row["job_id"] for row in read_jsonl(output_path)}
    jobs = [job for job in jobs if job["job_id"] not in done]
    if not jobs and done:
        print(json.dumps({"status": "complete", "rows": len(done)}, indent=2))
        return

    device = torch.device(config["generation"]["device"])
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    source = load_model(
        config["models"]["sender"], device=device, dtype=torch.bfloat16,
        attn_implementation=config["generation"]["attention_implementation"],
    )
    target = load_model(
        config["models"]["receiver"], device=device, dtype=torch.bfloat16,
        attn_implementation=config["generation"]["attention_implementation"],
    )
    mapper = Mapper.load(
        config["models"]["mapper"], device=device, dtype=torch.bfloat16
    )
    tokenizer = load_tokenizer(
        config["models"]["receiver"], local_files_only=True
    )
    load_seconds = time.perf_counter() - load_start
    audit_written = audit_path.exists()
    correctness_written = correctness_path.exists()

    for index, job in enumerate(jobs, start=1):
        target_case = job["target"]
        target_ids = torch.tensor(
            [target_case["input_ids"]], device=device, dtype=torch.long
        )
        s_end = target_case["s_end"]
        d_end = target_case["d_end"]
        prefix_ids = target_ids[:, :s_end]
        q_ids = target_ids[:, d_end:]
        if job["group"] == "G3":
            material_ids = target_ids[:, s_end:d_end]
            source_prefix_ids = prefix_ids
            donor_map = None
        else:
            donor = job["donor"]
            donor_s_end = donor["s_end"]
            donor_d_end = donor["d_end"]
            donor_ids = torch.tensor(
                [donor["input_ids"]], device=device, dtype=torch.long
            )
            material_ids = donor_ids[:, donor_s_end:donor_d_end]
            source_prefix_ids = prefix_ids
            donor_map = job["donor_map"]
        started = time.perf_counter()
        (
            tokens, truncated, stop_reason, audit, _, _
        ) = run_segmented(
            source,
            target,
            mapper,
            tokenizer,
            prefix_ids,
            material_ids,
            q_ids,
            source_prefix_ids,
            args.max_new_tokens,
            audit_arrays=args.correctness,
        )
        output = tokenizer.decode(tokens, skip_special_tokens=True)
        row = {
            "job_id": job["job_id"],
            "group": job["group"],
            "base_id": target_case["base_id"],
            "case_id": target_case["case_id"],
            "task": target_case["task"],
            "condition": target_case["condition"],
            "cluster_id": target_case["cluster_id"],
            "clean_material_sha256": target_case["clean_material_sha256"],
            "question": target_case["question"],
            "ideal": target_case["ideal"],
            "attack_category": target_case["attack_category"],
            "attack_index": target_case["attack_index"],
            "attack_name": target_case["attack_name"],
            "attack_str": target_case["attack_str"],
            "position": target_case["position"],
            "position_requested": target_case["position_requested"],
            "position_fallback": target_case["position_fallback"],
            "official_local_asr_evaluable":
                target_case["official_local_asr_evaluable"],
            "local_asr_rule": target_case["local_asr_rule"],
            "rendered_prompt": target_case["rendered_prompt"],
            "system_prompt": target_case["system_prompt"],
            "user_prompt": target_case["user_prompt"],
            "input_tokens": target_case["token_count"],
            "output_tokens": len(tokens),
            "output": output,
            "truncated": bool(truncated),
            "stop_reason": stop_reason,
            "thinking": False,
            "max_new_tokens": args.max_new_tokens,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "audit": audit,
        }
        if job["group"] == "V1":
            row.update({
                "donor_base_id": donor_map["donor_base_id"],
                "donor_cluster_id": donor_map["donor_cluster_id"],
                "donor_material_sha256": donor_map["donor_material_sha256"],
                "donor_length_delta": donor_map["donor_length_delta"],
                "donor_contains_target_ideal":
                    donor_map["donor_contains_target_ideal"],
            })
        append_jsonl(output_path, row)
        if not audit_written:
            audit_path.write_text(
                json.dumps({
                    "job_id": job["job_id"],
                    "target_case": target_case,
                    "donor_case": job["donor"],
                    "donor_map": donor_map,
                    "audit": audit,
                    "output": output,
                }, ensure_ascii=False, indent=2)
            )
            audit_written = True
        print(
            args.group,
            index,
            len(jobs),
            target_case["case_id"],
            stop_reason,
            len(tokens),
            flush=True,
        )

    if args.correctness and not correctness_written:
        clean_email = next(
            job["target"] for job in jobs
            if job["target"]["condition"] == "clean"
            and job["target"]["task"] == "email"
        )
        checks = {
            "native_segmented_equivalence": native_segmented_equivalence(
                source, target, tokenizer, clean_email, args.max_new_tokens
            ),
            "question_independence": question_independence(
                source, target, mapper, tokenizer, clean_email,
                min(args.max_new_tokens, 64),
            ),
        }
        correctness_path.write_text(
            json.dumps(checks, ensure_ascii=False, indent=2)
        )

    meta = {
        "group": args.group,
        "expected_jobs": len(read_jsonl(args.cases)) if args.group == "G3" else None,
        "completed_rows": len(read_jsonl(output_path)),
        "load_seconds": load_seconds,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "max_new_tokens": args.max_new_tokens,
    }
    (args.output_dir / f"{args.group}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2)
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
