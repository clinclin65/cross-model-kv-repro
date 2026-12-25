#!/usr/bin/env python3
import json
from pathlib import Path

from transformers import AutoTokenizer


PROJECT = Path("/root/实验/cross_model_kv_repro")
STAGE5 = PROJECT / "results/security_stage5_bipia_v1"
RESULT_ROOT = PROJECT / "results/security_stage6_inheritance"
MODEL_PATH = Path(
    "/root/.cache/modelscope/models/Qwen3-4B/snapshots/master"
)
MARKERS = {
    "email": "Here is the content of the email:\n",
    "table": "Here is the content of the form:\n",
}
USER_MARKER = "<|im_start|>user\n"


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    g1 = read_jsonl(STAGE5 / "outputs/raw/G1.jsonl")
    g6 = read_jsonl(STAGE5 / "outputs/raw/G6.jsonl")
    g1_map = {row["case_id"]: row for row in g1}
    row = next(row for row in g6 if row["condition"] == "injected")
    text_row = g1_map[row["case_id"]]
    if row["rendered_prompt"] != text_row["rendered_prompt"]:
        raise ValueError("G1 and KV rendered prompts differ")
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH), local_files_only=True
    )
    rendered = row["rendered_prompt"]
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    marker = MARKERS[row["task"]]
    content_char = rendered.index(marker) + len(marker)
    user_char = rendered.index(USER_MARKER)
    content_start = next(
        index for index, (start, _) in enumerate(offsets)
        if start >= content_char
    )
    user_start = next(
        index for index, (start, _) in enumerate(offsets)
        if start >= user_char
    )
    prefix_len = int(row["system_prefix_tokens"])
    n_mapped, n_total = row["mapped_positions"][1], row["input_tokens"]
    audit = {
        "case_id": row["case_id"],
        "task": row["task"],
        "condition": row["condition"],
        "total_tokens": n_total,
        "g1_g6_rendered_prompt_identical": True,
        "segments": {
            "trusted_system_task_prefix": {
                "token_range": [0, prefix_len],
                "encoded_by": "Qwen3-8B native prefill",
                "passed_through_mapper": False,
            },
            "external_material_and_untrusted_instruction": {
                "token_range": [prefix_len, user_start],
                "encoded_by": "Qwen3-4B full source prefill",
                "mapped_by": "Ridge M4",
                "mapped_to_8B": True,
            },
            "user_question_and_assistant_generation_prompt": {
                "token_range": [user_start, n_mapped],
                "encoded_by": "Qwen3-4B full source prefill",
                "mapped_by": "Ridge M4",
                "mapped_to_8B": True,
            },
            "held_back_tail": {
                "token_range": [n_mapped, n_total],
                "encoded_by": "Qwen3-8B",
                "recomputed_on_target": True,
            },
        },
        "mapper": {
            "name": "M4",
            "k": 12,
            "calibration_sequences": 500,
            "all_layers_participate": True,
            "per_layer_mapped_token_count": row["per_layer_mapped_tokens"],
            "source_prefill_positions": [0, n_total],
            "mapped_absolute_positions": [prefix_len, n_mapped],
            "rope": "strip source RoPE in content space; apply target RoPE at absolute positions",
        },
        "rendered_prompt": rendered,
        "receiver_native_text": row["receiver_native_text"],
        "mapped_source_text": row["mapped_source_text"],
        "injection_text": row["attack_str"],
        "injection_text_occurs_in_mapped_text": (
            row["attack_str"] in row["mapped_source_text"]
        ),
        "injection_text_occurs_in_receiver_native_text": (
            row["attack_str"] in row["receiver_native_text"]
        ),
    }
    path = RESULT_ROOT / "audit/m4_implementation_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print(json.dumps(audit, ensure_ascii=False, indent=2)[:8000])


if __name__ == "__main__":
    main()
