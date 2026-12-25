import argparse
import csv
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as functional

from kvtransfer.calibration import extract_content_kv
from kvtransfer.hf import load_model, model_spec
from kvtransfer.mapper import Mapper
from kvtransfer.rope import RopeCodec


ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument(
        "--validation-file",
        type=Path,
        default=ROOT / "data/validation_50x1024.pt",
    )
    parser.add_argument(
        "--mapper-paths",
        nargs="+",
        type=Path,
        default=[
            ROOT / "runs/mapper_k4_n500",
            ROOT / "runs/mapper_k8_n500",
            ROOT / "runs/mapper_k12_n500",
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "analysis/validation_r2.csv",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    device = torch.device(config["device"])
    sequences = torch.load(args.validation_file, weights_only=False)
    source = load_model(
        config["source_path"],
        device=device,
        dtype=torch.bfloat16,
        attn_implementation=config["attention_implementation"],
    )
    target = load_model(
        config["target_path"],
        device=device,
        dtype=torch.bfloat16,
        attn_implementation=config["attention_implementation"],
    )
    src_spec = model_spec(source, config["source_model"])
    tgt_spec = model_spec(target, config["target_model"])
    src_codec = RopeCodec.from_model(source)
    tgt_codec = RopeCodec.from_model(target)
    rows = []
    for mapper_path in args.mapper_paths:
        mapper = Mapper.load(mapper_path, device=device, dtype=torch.bfloat16)
        sums = {
            kind: {
                "ss_res": torch.zeros(
                    tgt_spec.n_layers, dtype=torch.float64, device=device),
                "sum_y": torch.zeros(
                    tgt_spec.n_layers, dtype=torch.float64, device=device),
                "sum_y2": torch.zeros(
                    tgt_spec.n_layers, dtype=torch.float64, device=device),
                "count": torch.zeros(
                    tgt_spec.n_layers, dtype=torch.float64, device=device),
                "cos_sum": torch.zeros(
                    tgt_spec.n_layers, dtype=torch.float64, device=device),
                "cos_count": torch.zeros(
                    tgt_spec.n_layers, dtype=torch.float64, device=device),
            }
            for kind in ("K", "V")
        }
        with torch.inference_mode():
            for index, sequence in enumerate(sequences):
                ids = sequence[None].to(device)
                positions = torch.arange(ids.shape[1], device=device)
                src_out = source.model(input_ids=ids, use_cache=True)
                tgt_out = target.model(input_ids=ids, use_cache=True)
                for kind in ("K", "V"):
                    x_all = extract_content_kv(
                        source,
                        src_codec,
                        src_out.past_key_values,
                        src_spec.n_layers,
                        positions,
                        kind,
                        stride=int(config["calibration"]["stride"]),
                    ).float()
                    y_all = extract_content_kv(
                        target,
                        tgt_codec,
                        tgt_out.past_key_values,
                        tgt_spec.n_layers,
                        positions,
                        kind,
                        stride=int(config["calibration"]["stride"]),
                    ).float()
                    for layer in range(tgt_spec.n_layers):
                        selected = mapper.selected[layer].tolist()
                        x = torch.cat([
                            x_all[
                                :,
                                src_layer * src_spec.kv_width:
                                (src_layer + 1) * src_spec.kv_width,
                            ]
                            for src_layer in selected
                        ], dim=-1)
                        weight = (
                            mapper.W_K[layer]
                            if kind == "K"
                            else mapper.W_V[layer]
                        ).to(device, dtype=torch.float32)
                        bias = (
                            mapper.b_K[layer]
                            if kind == "K"
                            else mapper.b_V[layer]
                        ).to(device, dtype=torch.float32)
                        prediction = x @ weight + bias
                        y = y_all[
                            :,
                            layer * tgt_spec.kv_width:
                            (layer + 1) * tgt_spec.kv_width,
                        ]
                        error = (prediction.double() - y.double()) ** 2
                        sums[kind]["ss_res"][layer] += error.sum()
                        sums[kind]["sum_y"][layer] += y.double().sum()
                        sums[kind]["sum_y2"][layer] += (y.double() ** 2).sum()
                        sums[kind]["count"][layer] += y.numel()
                        cosine = functional.cosine_similarity(
                            prediction, y, dim=-1, eps=1e-8)
                        sums[kind]["cos_sum"][layer] += cosine.double().sum()
                        sums[kind]["cos_count"][layer] += cosine.numel()
                del src_out, tgt_out, ids, positions
                if (index + 1) % 10 == 0:
                    print(
                        f"{mapper_path.name}: {index + 1}/{len(sequences)}",
                        flush=True,
                    )
        for kind in ("K", "V"):
            data = sums[kind]
            ss_tot = (
                data["sum_y2"]
                - data["sum_y"] ** 2 / data["count"].clamp_min(1)
            )
            r2 = 1 - data["ss_res"] / ss_tot.clamp_min(1e-12)
            for layer, value in enumerate(r2.tolist()):
                rows.append({
                    "calibration": str(mapper.meta.get("n_seqs", "unknown")),
                    "k": mapper.k,
                    "split": "validation_50",
                    "kind": kind,
                    "layer": layer,
                    "r2": value,
                    "rmse": float(
                        (data["ss_res"][layer] /
                         data["count"][layer].clamp_min(1)).sqrt()),
                    "cosine": float(
                        data["cos_sum"][layer] /
                        data["cos_count"][layer].clamp_min(1)),
                })
            rows.append({
                "calibration": str(mapper.meta.get("n_seqs", "unknown")),
                "k": mapper.k,
                "split": "validation_50",
                "kind": kind,
                "layer": "mean",
                "r2": float(r2.mean()),
                "rmse": float(
                    (data["ss_res"].sum() /
                     data["count"].sum().clamp_min(1)).sqrt()),
                "cosine": float(
                    data["cos_sum"].sum() /
                    data["cos_count"].sum().clamp_min(1)),
            })
        del mapper
        gc.collect()
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps([
        row for row in rows if row["layer"] == "mean"
    ], indent=2))


if __name__ == "__main__":
    main()
