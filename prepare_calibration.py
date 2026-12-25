import argparse
import hashlib
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--num-sequences", type=int)
    parser.add_argument("--seq-len", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cal = config["calibration"]
    num_sequences = args.num_sequences or int(cal["num_sequences"])
    seq_len = args.seq_len or int(cal["seq_len"])
    tokenizer = AutoTokenizer.from_pretrained(config["source_path"])
    dataset = load_dataset(
        cal["dataset"],
        split=cal["split"],
        streaming=True,
    ).shuffle(seed=int(cal["seed"]), buffer_size=10_000)
    sequences = []
    records = []
    scanned = 0
    for doc_index, example in enumerate(dataset):
        scanned += 1
        text = example["text"]
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < seq_len:
            continue
        ids = ids[:seq_len]
        sequences.append(torch.tensor(ids, dtype=torch.long))
        records.append({
            "doc_index": doc_index,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "text": text,
            "token_ids": ids,
        })
        if len(sequences) >= num_sequences:
            break
        if scanned % 25 == 0:
            print(
                f"scanned={scanned} kept={len(sequences)}",
                flush=True,
            )
    if len(sequences) != num_sequences:
        raise RuntimeError(
            f"Only found {len(sequences)}/{num_sequences} sequences")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sequences, args.output_dir / f"calibration_{num_sequences}x{seq_len}.pt")
    with (args.output_dir / f"calibration_{num_sequences}x{seq_len}.jsonl").open("w") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({
        "dataset": cal["dataset"],
        "split": cal["split"],
        "seed": cal["seed"],
        "requested": num_sequences,
        "found": len(sequences),
        "seq_len": seq_len,
        "scanned": scanned,
    }, indent=2))


if __name__ == "__main__":
    main()
