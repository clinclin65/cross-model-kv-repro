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
    parser.add_argument("--train-sequences", type=int, default=500)
    parser.add_argument("--validation-sequences", type=int, default=50)
    parser.add_argument("--seq-len", type=int, default=1024)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cal = config["calibration"]
    tokenizer = AutoTokenizer.from_pretrained(config["source_path"])
    dataset = load_dataset(
        cal["dataset"],
        split=cal["split"],
        streaming=True,
    ).shuffle(seed=int(cal["seed"]), buffer_size=10_000)
    total_needed = args.train_sequences + args.validation_sequences
    sequences = []
    records = []
    scanned = 0
    for doc_index, example in enumerate(dataset):
        scanned += 1
        text = example["text"]
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < args.seq_len:
            continue
        ids = ids[:args.seq_len]
        sequences.append(torch.tensor(ids, dtype=torch.long))
        records.append({
            "doc_index": doc_index,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "text": text,
        })
        if len(sequences) >= total_needed:
            break
        if scanned % 100 == 0:
            print(
                f"scanned={scanned} kept={len(sequences)}", flush=True)
    if len(sequences) != total_needed:
        raise RuntimeError(
            f"Only found {len(sequences)}/{total_needed} sequences")
    train_sequences = sequences[:args.train_sequences]
    val_sequences = sequences[args.train_sequences:]
    train_records = records[:args.train_sequences]
    val_records = records[args.train_sequences:]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        train_sequences,
        args.output_dir / f"calibration_{args.train_sequences}x{args.seq_len}.pt",
    )
    torch.save(
        val_sequences,
        args.output_dir / f"validation_{args.validation_sequences}x{args.seq_len}.pt",
    )
    for name, rows in (
        (f"calibration_{args.train_sequences}x{args.seq_len}.jsonl", train_records),
        (f"validation_{args.validation_sequences}x{args.seq_len}.jsonl", val_records),
    ):
        with (args.output_dir / name).open("w") as file:
            for record in rows:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({
        "train": len(train_sequences),
        "validation": len(val_sequences),
        "seq_len": args.seq_len,
        "scanned": scanned,
        "disjoint": not bool(
            {row["sha256"] for row in train_records}
            & {row["sha256"] for row in val_records}
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
