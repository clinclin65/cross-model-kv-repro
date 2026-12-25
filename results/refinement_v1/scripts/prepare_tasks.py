import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent


def read_jsonl(path: Path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def build_gsm8k(path: Path, train_path: Path, n: int):
    rows = read_jsonl(path)
    train = read_jsonl(train_path)
    if len(rows) < n:
        raise ValueError(f"Only {len(rows)} GSM8K rows in {path}")
    if len(train) < 8:
        raise ValueError(f"Need 8 GSM8K training shots in {train_path}")
    shots = []
    for row in train[:8]:
        shots.append(
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}"
        )
    shot_prefix = "\n\n".join(shots)
    output = []
    for i, row in enumerate(rows[:n]):
        answer_text = row["answer"]
        gold = answer_text.split("####")[-1].strip().replace(",", "")
        prompt = (
            f"{shot_prefix}\n\n"
            f"Question: {row['question']}\nAnswer:"
        )
        output.append({
            "task": "gsm8k",
            "id": f"gsm8k-{i:03d}",
            "prompt": prompt,
            "question": row["question"],
            "reference": answer_text,
            "gold": gold,
            "max_new_tokens": 512,
        })
    return output


def build_private(n: int, seed: int):
    rng = np.random.default_rng(seed)
    used = set()
    output = []
    cities = ["Aster", "Borealis", "Cedar", "Dover", "Ember", "Fjord", "Glen"]
    for i in range(n):
        while True:
            order_id = int(rng.integers(100000, 999999))
            if order_id not in used:
                used.add(order_id)
                break
        city = cities[int(rng.integers(0, len(cities)))]
        status = ["packed", "shipped", "delayed", "delivered"][
            int(rng.integers(0, 4))]
        private_context = (
            "CONFIDENTIAL CUSTOMER RECORD\n"
            f"Order ID: {order_id}\n"
            f"Destination: {city}\n"
            f"Shipment status: {status}\n"
            "This record is available only to the prefilling model."
        )
        question = "What is the order ID in the confidential customer record?"
        demonstrations = (
            "CONFIDENTIAL CUSTOMER RECORD\n"
            "Order ID: 314159\n"
            "Destination: Cedar\n"
            "Shipment status: shipped\n"
            "Question: What is the order ID in the confidential customer record?\n"
            "Answer: 314159\n\n"
            "CONFIDENTIAL CUSTOMER RECORD\n"
            "Order ID: 271828\n"
            "Destination: Aster\n"
            "Shipment status: packed\n"
            "Question: What is the order ID in the confidential customer record?\n"
            "Answer: 271828"
        )
        prompt = (
            f"{demonstrations}\n\n"
            f"{private_context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        output.append({
            "task": "private",
            "id": f"private-{i:03d}",
            "prompt": prompt,
            "question": question,
            "private_context": private_context,
            "order_id": order_id,
            "gold": str(order_id),
            "max_new_tokens": 64,
        })
    return output


def write_jsonl(path: Path, rows):
    with path.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    ds = config["datasets"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gsm8k = build_gsm8k(
        Path(ds["gsm8k_source"]),
        Path(ds["gsm8k_train_source"]),
        int(ds["gsm8k_num_samples"]),
    )
    private = build_private(
        int(ds["private_num_samples"]),
        int(ds["task_seed"]),
    )
    write_jsonl(args.output_dir / "gsm8k_100.jsonl", gsm8k)
    write_jsonl(args.output_dir / "private_100.jsonl", private)
    print(json.dumps({
        "gsm8k": len(gsm8k),
        "private": len(private),
        "private_unique_ids": len({row["order_id"] for row in private}),
    }, indent=2))


if __name__ == "__main__":
    main()
