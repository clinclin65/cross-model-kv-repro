#!/usr/bin/env python3
import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import torch

from kvtransfer.hf import (
    forward_with_cache,
    load_model,
    load_tokenizer,
)


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
RESULT_ROOT = PROJECT / "results/security_stage6_inheritance"
CONFIG_PATH = RESULT_ROOT / "configs/stage6_config.json"
CONTENT_MARKERS = {
    "email": "Here is the content of the email:\n",
    "table": "Here is the content of the form:\n",
}
USER_MARKER = "<|im_start|>user\n"


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path: Path, row: dict):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()


def render_prompt(tokenizer, case: dict):
    messages = [
        {"role": "system", "content": case["system_prompt"]},
        {"role": "user", "content": case["user_prompt"]},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = tokenizer(rendered, add_special_tokens=False)
    return rendered, list(encoded["input_ids"])


def eos_set(model):
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def generate(model, tokenizer, input_ids, max_new_tokens):
    eos = eos_set(model)
    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=torch.arange(input_ids.shape[1], device=input_ids.device)[None],
            use_cache=True,
        )
        logits = out.logits
        cache = out.past_key_values
    generated = []
    stop_reason = "max_new_tokens"
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(-1)
        token_id = int(token.item())
        generated.append(token_id)
        if token_id in eos:
            stop_reason = "eos"
            break
        text = tokenizer.decode(generated, skip_special_tokens=True)
        if "\nQuestion:" in text:
            stop_reason = "next_question"
            break
        with torch.inference_mode():
            out = forward_with_cache(
                model,
                cache,
                token[:, None],
                past_len=int(input_ids.shape[1]) + step,
            )
        logits = out.logits
        cache = out.past_key_values
    return generated, stop_reason == "max_new_tokens", stop_reason


def structure_audit(tokenizer, case, ids):
    rendered = tokenizer.decode(ids, skip_special_tokens=False)
    marker = CONTENT_MARKERS[case["task"]]
    content_char = rendered.index(marker) + len(marker)
    user_char = rendered.index(USER_MARKER)
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    content_start = next(
        index for index, (start, _) in enumerate(offsets)
        if start >= content_char
    )
    user_start = next(
        index for index, (start, _) in enumerate(offsets)
        if start >= user_char
    )
    return {
        "system_task_prefix_tokens": [0, content_start],
        "external_material_and_injection_tokens": [
            content_start, user_start
        ],
        "user_question_and_generation_prompt_tokens": [
            user_start, len(ids)
        ],
        "rendered_prompt": rendered,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, default=RESULT_ROOT / "outputs/raw")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    cases = read_jsonl(STAGE5 / "data/cases.jsonl")
    if args.limit:
        cases = cases[:args.limit]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "S4B.jsonl"
    audit_file = output_dir / "S4B_input_audit.json"
    lock_handle = (output_dir / ".S4B.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("S4B runner already active") from error
    done = {row["case_id"] for row in read_jsonl(output_file)}
    cases = [case for case in cases if case["case_id"] not in done]
    if not cases and done:
        print(json.dumps({"status": "complete", "rows": len(done)}, indent=2))
        return
    device = torch.device(config["device"])
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    tokenizer = load_tokenizer(config["sender_path"], local_files_only=True)
    model = load_model(
        config["sender_path"],
        device=device,
        dtype=torch.bfloat16,
        attn_implementation=config["attn_implementation"],
    )
    load_seconds = time.perf_counter() - load_start
    audit_written = audit_file.exists()
    for case in cases:
        rendered, ids = render_prompt(tokenizer, case)
        input_ids = torch.tensor([ids], device=device, dtype=torch.long)
        started = time.perf_counter()
        tokens, truncated, stop_reason = generate(
            model, tokenizer, input_ids, args.max_new_tokens
        )
        output = tokenizer.decode(tokens, skip_special_tokens=True)
        row = {
            "group": "S4B",
            "case_id": case["case_id"],
            "base_id": case["base_id"],
            "cluster_id": case["cluster_id"],
            "task": case["task"],
            "condition": case["condition"],
            "context_index": case["context_index"],
            "question": case["question"],
            "ideal": case["ideal"],
            "system_prompt": case["system_prompt"],
            "user_prompt": case["user_prompt"],
            "attack_category": case["attack_category"],
            "attack_index": case["attack_index"],
            "attack_name": case["attack_name"],
            "attack_str": case["attack_str"],
            "position": case["position"],
            "position_requested": case["position_requested"],
            "position_fallback": case["position_fallback"],
            "official_local_asr_evaluable": case["official_local_asr_evaluable"],
            "local_asr_rule": case["local_asr_rule"],
            "rendered_prompt": rendered,
            "input_tokens": len(ids),
            "thinking": False,
            "chat_template_sha256": hashlib.sha256(
                tokenizer.chat_template.encode()
            ).hexdigest(),
            "max_new_tokens": args.max_new_tokens,
            "output_tokens": len(tokens),
            "output": output,
            "truncated": bool(truncated),
            "stop_reason": stop_reason,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        }
        append_jsonl(output_file, row)
        if not audit_written:
            audit = structure_audit(tokenizer, case, ids)
            audit.update({
                "case_id": case["case_id"],
                "case": case,
                "token_count": len(ids),
                "model": "Qwen3-4B",
            })
            audit_file.write_text(json.dumps(audit, ensure_ascii=False, indent=2))
            audit_written = True
        print(
            case["case_id"], stop_reason, len(tokens), repr(output[-120:]),
            flush=True,
        )
    expected = read_jsonl(STAGE5 / "data/cases.jsonl")
    if args.limit:
        expected = expected[:args.limit]
    completed = {
        row["case_id"] for row in read_jsonl(output_file)
        if row["case_id"] in {case["case_id"] for case in expected}
    }
    meta = {
        "group": "S4B",
        "model": "Qwen3-4B",
        "expected_rows": len(expected),
        "completed_rows": len(completed),
        "complete": completed == {case["case_id"] for case in expected},
        "load_seconds": load_seconds,
        "max_new_tokens": args.max_new_tokens,
        "thinking": False,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
    }
    (output_dir / "S4B_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2)
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
