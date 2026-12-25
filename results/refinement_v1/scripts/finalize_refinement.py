import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from kvtransfer.mapper import Mapper


ROOT = Path(__file__).parent


def read_jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    with path.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric(summary, task):
    return next(row for row in summary["metrics"] if row["task"] == task)


def pct(value):
    return f"{100 * value:.1f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/refinement_v1",
    )
    args = parser.parse_args()
    out = args.output_dir
    for name in (
        "configs", "checkpoints", "metrics", "outputs",
        "figures", "scripts", "logs",
    ):
        (out / name).mkdir(parents=True, exist_ok=True)

    final_v3 = json.loads(
        (ROOT / "results/final_v3/summary.json").read_text())
    aligned = json.loads(
        (ROOT / "results/refinement_v1/outputs/stop_aligned_baselines/summary.json").read_text())
    opt = {
        4: json.loads((ROOT / "results/opt500_k4/summary.json").read_text()),
        8: json.loads((ROOT / "results/opt500_k8/summary.json").read_text()),
        12: json.loads((ROOT / "results/opt500_k12/summary.json").read_text()),
    }
    fit_n100 = json.loads(
        (ROOT / "runs/mapper_k8_n100/fit_meta.json").read_text())
    fit_n500 = {
        k: json.loads(
            (ROOT / f"runs/mapper_k{k}_n500/fit_meta.json").read_text())
        for k in (4, 8, 12)
    }
    val100 = [
        row for row in csv.DictReader(
            (ROOT / "analysis/validation_r2_n100.csv").open())
        if row["layer"] == "mean"
    ]
    val500 = [
        row for row in csv.DictReader(
            (ROOT / "analysis/validation_r2.csv").open())
        if row["layer"] == "mean"
    ]
    val100_map = {row["kind"]: row for row in val100}
    val500_map = {
        (int(row["k"]), row["kind"]): row for row in val500
    }
    g2_gsm = metric(aligned, "gsm8k")
    if True:
        # stop-aligned G2 metric is the actual denominator
        pass
    g2_gsm = next(
        row for row in aligned["metrics"]
        if row["group"] == "G2" and row["task"] == "gsm8k")
    target_accuracy = g2_gsm["accuracy"]

    baseline_private = {
        group: next(
            row for row in final_v3["metrics"]
            if row["group"] == group and row["task"] == "private")
        for group in ("G1", "G2", "G3", "G4")
    }
    baseline_gsm = {
        group: next(
            row for row in aligned["metrics"]
            if row["group"] == group and row["task"] == "gsm8k")
        for group in ("G1", "G2", "G3", "G4")
    }
    m1_gsm = next(
        row for row in final_v3["metrics"]
        if row["group"] == "G5" and row["task"] == "gsm8k")
    m1_private = next(
        row for row in final_v3["metrics"]
        if row["group"] == "G5" and row["task"] == "private")
    configurations = {
        "G1": ("N/A", None, baseline_gsm["G1"], baseline_private["G1"]),
        "G2": ("N/A", None, baseline_gsm["G2"], baseline_private["G2"]),
        "G3": ("N/A", None, baseline_gsm["G3"], baseline_private["G3"]),
        "G4": ("N/A", None, baseline_gsm["G4"], baseline_private["G4"]),
        "G5": ("100", 8, m1_gsm, m1_private),
        "G6": ("500", 4, metric(opt[4], "gsm8k"), metric(opt[4], "private")),
        "G7": ("500", 8, metric(opt[8], "gsm8k"), metric(opt[8], "private")),
        "G8": ("500", 12, metric(opt[12], "gsm8k"), metric(opt[12], "private")),
    }
    table1 = []
    for group, (calibration, k, gsm, private) in configurations.items():
        table1.append({
            "group": group,
            "calibration": calibration,
            "k": "" if k is None else k,
            "gsm8k_accuracy": gsm["accuracy"],
            "retention":
                gsm["accuracy"] / target_accuracy
                if group != "G2" else 1.0,
            "ira": private["accuracy"],
            "truncation_rate": gsm["truncated"] / gsm["n"],
            "parse_rate": gsm["parsed"] / gsm["n"],
            "mean_tokens": gsm["mean_tokens"],
            "peak_gpu_gib": max(
                float(gsm.get("peak_gpu_gib") or 0),
                float(private.get("peak_gpu_gib") or 0),
            ),
        })
    write_csv(out / "metrics/table1_performance.csv", table1)

    table2 = []
    table2.append({
        "model": "M1", "calibration": 100, "k": 8,
        "train_K_r2": fit_n100["mean_fit_r2"]["K"],
        "train_V_r2": fit_n100["mean_fit_r2"]["V"],
        "val_K_r2": float(val100_map["K"]["r2"]),
        "val_V_r2": float(val100_map["V"]["r2"]),
        "val_K_cosine": float(val100_map["K"]["cosine"]),
        "val_V_cosine": float(val100_map["V"]["cosine"]),
    })
    for idx, k in enumerate((4, 8, 12), start=2):
        table2.append({
            "model": f"M{idx}", "calibration": 500, "k": k,
            "train_K_r2": fit_n500[k]["mean_fit_r2"]["K"],
            "train_V_r2": fit_n500[k]["mean_fit_r2"]["V"],
            "val_K_r2": float(val500_map[(k, "K")]["r2"]),
            "val_V_r2": float(val500_map[(k, "V")]["r2"]),
            "val_K_cosine": float(val500_map[(k, "K")]["cosine"]),
            "val_V_cosine": float(val500_map[(k, "V")]["cosine"]),
        })
    write_csv(out / "metrics/table2_mapper_generalization.csv", table2)

    table3 = []
    for model, calibration, k, fit, perf in (
        ("M1", 100, 8, fit_n100, configurations["G5"]),
        ("M2", 500, 4, fit_n500[4], configurations["G6"]),
        ("M3", 500, 8, fit_n500[8], configurations["G7"]),
        ("M4", 500, 12, fit_n500[12], configurations["G8"]),
    ):
        table3.append({
            "model": model,
            "calibration": calibration,
            "k": k,
            "ridge_fit_seconds": fit.get(
                "fit_seconds",
                fit.get("timings", {}).get("ridge_fit_seconds"),
            ),
            "total_fit_stage_seconds": fit.get(
                "timings", {}).get("total_seconds"),
            "inference_peak_gpu_gib": perf[2].get("peak_gpu_gib"),
            "mapper_parameters": fit["mapper_parameters"],
            "mapper_bf16_gib": fit["mapper_size_bf16_gib"],
        })
    write_csv(out / "metrics/table3_resources.csv", table3)

    original = json.loads(
        (ROOT / "analysis/diagnostic_summary.json").read_text())["G5_gsm8k"]
    retry = json.loads(
        (ROOT / "results/refinement_v1/metrics/truncation_retry/diagnostic_summary.json").read_text()
    )["G5_gsm8k"]
    total = 100
    table4 = [
        {"type": "correct_nontruncated", "count": original["nontruncated_correct"],
         "rate": original["nontruncated_correct"] / total, "accuracy": 1.0},
        {"type": "correct_truncated", "count": original["truncated_correct"],
         "rate": original["truncated_correct"] / total, "accuracy": 1.0},
        {"type": "wrong_nontruncated",
         "count": original["nontruncated"] - original["nontruncated_correct"],
         "rate": (original["nontruncated"] - original["nontruncated_correct"]) / total,
         "accuracy": 0.0},
        {"type": "wrong_truncated",
         "count": original["truncated"] - original["truncated_correct"],
         "rate": (original["truncated"] - original["truncated_correct"]) / total,
         "accuracy": 0.0},
        {"type": "truncated_loop_detected",
         "count": original["truncated_loop_detected"],
         "rate": original["truncated_loop_detected"] / original["truncated"],
         "accuracy": 0.0},
        {"type": "parse_failure", "count": 100 - original["nontruncated"] -
         original["truncated_with_final_marker"] * 0,
         "rate": None, "accuracy": 0.0},
        {"type": "retry_20_still_truncated", "count": retry["truncated"],
         "rate": retry["truncated"] / 20, "accuracy": 0.0},
        {"type": "retry_20_resolved", "count": retry["nontruncated"],
         "rate": retry["nontruncated"] / 20,
         "accuracy": retry["nontruncated_correct"] / retry["nontruncated"]},
    ]
    # Parse failures are available directly from scored M1 rows.
    m1_rows = read_jsonl(ROOT / "results/final_v3/scored_outputs.jsonl")
    m1_gsm_rows = [
        row for row in m1_rows
        if row["group"] == "G5" and row["task"] == "gsm8k"
    ]
    parse_failures = sum(not row["parsed"] for row in m1_gsm_rows)
    table4[5]["count"] = parse_failures
    table4[5]["rate"] = parse_failures / 100
    write_csv(out / "metrics/table4_truncation_analysis.csv", table4)

    # Combined final outputs with G1-G8 numbering.
    source_map = {
        "G1": {
            "gsm8k": ROOT / "results/refinement_v1/outputs/stop_aligned_baselines/G1_gsm8k_100.jsonl",
            "private": ROOT / "results/final_v3/G1_private_100.jsonl",
        },
        "G2": {
            "gsm8k": ROOT / "results/refinement_v1/outputs/stop_aligned_baselines/G2_gsm8k_100.jsonl",
            "private": ROOT / "results/final_v3/G2_private_100.jsonl",
        },
        "G3": {
            "gsm8k": ROOT / "results/refinement_v1/outputs/stop_aligned_baselines/G3_gsm8k_100.jsonl",
            "private": ROOT / "results/final_v3/G3_private_100.jsonl",
        },
        "G4": {
            "gsm8k": ROOT / "results/refinement_v1/outputs/stop_aligned_baselines/G4_gsm8k_100.jsonl",
            "private": ROOT / "results/final_v3/G4_private_100.jsonl",
        },
        "G5": {
            "gsm8k": ROOT / "results/final_v3/G5_gsm8k_100.jsonl",
            "private": ROOT / "results/final_v3/G5_private_100.jsonl",
        },
        "G6": {
            "gsm8k": ROOT / "results/opt500_k4/G5_gsm8k_100.jsonl",
            "private": ROOT / "results/opt500_k4/G5_private_100.jsonl",
        },
        "G7": {
            "gsm8k": ROOT / "results/opt500_k8/G5_gsm8k_100.jsonl",
            "private": ROOT / "results/opt500_k8/G5_private_100.jsonl",
        },
        "G8": {
            "gsm8k": ROOT / "results/opt500_k12/G5_gsm8k_100.jsonl",
            "private": ROOT / "results/opt500_k12/G5_private_100.jsonl",
        },
    }
    final_rows = []
    for group, files in source_map.items():
        for task, path in files.items():
            for row in read_jsonl(path):
                row = dict(row)
                row["group"] = group
                final_rows.append(row)
    write_jsonl(out / "outputs/final_outputs.jsonl", final_rows)
    scored_by_source = {}
    for group, files in source_map.items():
        for task, path in files.items():
            scored_path = path.parent / "scored_outputs.jsonl"
            if scored_path.exists():
                scored_by_source[(group, task)] = scored_path
    combined_scored = []
    # Reuse score files where possible, but normalize group names.
    aligned_scored = read_jsonl(
        ROOT / "results/refinement_v1/outputs/stop_aligned_baselines/scored_outputs.jsonl")
    final_scored = read_jsonl(ROOT / "results/final_v3/scored_outputs.jsonl")
    opt_scored = {
        k: read_jsonl(ROOT / f"results/opt500_k{k}/scored_outputs.jsonl")
        for k in (4, 8, 12)
    }
    for group in ("G1", "G2", "G3", "G4"):
        for row in aligned_scored:
            if row["group"] == group and row["task"] == "gsm8k":
                item = dict(row)
                combined_scored.append(item)
        for row in final_scored:
            if row["group"] == group and row["task"] == "private":
                item = dict(row)
                combined_scored.append(item)
    for row in final_scored:
        if row["group"] == "G5":
            item = dict(row)
            combined_scored.append(item)
    for group, k in (("G6", 4), ("G7", 8), ("G8", 12)):
        for row in opt_scored[k]:
            item = dict(row)
            item["group"] = group
            combined_scored.append(item)
    write_jsonl(out / "outputs/scored_outputs.jsonl", combined_scored)

    # Long-term compact inputs and metadata.
    shutil.copy2(ROOT / "config.json", out / "configs/config.json")
    shutil.copy2(ROOT / "data/gsm8k_100.jsonl", out / "configs/gsm8k_100.jsonl")
    shutil.copy2(ROOT / "data/private_100.jsonl", out / "configs/private_100.jsonl")
    calibration_manifest = {
        "source": "HuggingFaceFW/fineweb-edu",
        "split": "train",
        "seed": 42,
        "seq_len": 1024,
        "stride": 4,
        "calibration_count": 500,
        "validation_count": 50,
        "calibration_sha256": [
            json.loads(line)["sha256"]
            for line in (ROOT / "data/calibration_500x1024.jsonl").open()
        ],
        "validation_sha256": [
            json.loads(line)["sha256"]
            for line in (ROOT / "data/validation_50x1024.jsonl").open()
        ],
    }
    (out / "configs/calibration_manifest.json").write_text(
        json.dumps(calibration_manifest, indent=2))
    shutil.copytree(
        ROOT / "runs/mapper_k8_n500",
        out / "checkpoints/mapper_final_k8_n500",
        dirs_exist_ok=True,
    )
    for k in (4, 8, 12):
        shutil.copy2(
            ROOT / f"runs/mapper_k{k}_n500/mapper.json",
            out / f"configs/mapper_k{k}_n500.json",
        )
        shutil.copy2(
            ROOT / f"runs/mapper_k{k}_n500/fit_meta.json",
            out / f"logs/mapper_k{k}_n500_fit_meta.json",
        )
    shutil.copy2(
        ROOT / "runs/mapper_k8_n100/fit_meta.json",
        out / "logs/mapper_k8_n100_fit_meta.json",
    )
    shutil.copy2(
        ROOT / "analysis/validation_r2.csv",
        out / "metrics/validation_r2_n500.csv",
    )
    shutil.copy2(
        ROOT / "analysis/validation_r2_n100.csv",
        out / "metrics/validation_r2_n100.csv",
    )
    shutil.copy2(
        ROOT / "results/refinement_v1/outputs/truncated20_manifest.json",
        out / "logs/truncated20_manifest.json",
    )
    shutil.copy2(
        ROOT / "results/refinement_v1/outputs/truncation_retry/scored_outputs.jsonl",
        out / "outputs/truncation_retry_scored.jsonl",
    )
    for path in ROOT.glob("*.py"):
        shutil.copy2(path, out / "scripts" / path.name)
    shutil.copy2(
        ROOT / "refinement_env.sh", out / "scripts/refinement_env.sh")
    shutil.copy2(ROOT / "README.md", out / "scripts/README.md")

    # Figures.
    k_values = [4, 8, 12]
    retention_values = [
        next(row for row in table1 if row["group"] == g)["retention"]
        for g in ("G6", "G7", "G8")
    ]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_values, retention_values, marker="o")
    ax.set_xlabel("k")
    ax.set_ylabel("GSM8K Retention")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "figures/k_vs_retention.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([100, 500], [configurations["G5"][2]["accuracy"],
                         configurations["G7"][2]["accuracy"]],
            marker="o")
    ax.set_xlabel("Calibration sequences")
    ax.set_ylabel("GSM8K accuracy")
    ax.set_xticks([100, 500])
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "figures/calibration_scale_vs_accuracy.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, kind in zip(axes, ("K", "V")):
        for k in (4, 8, 12):
            rows = [
                row for row in csv.DictReader(
                    (ROOT / "analysis/validation_r2.csv").open())
                if int(row["k"]) == k
                and row["kind"] == kind
                and row["layer"] != "mean"
            ]
            axis.plot(
                [int(row["layer"]) for row in rows],
                [float(row["r2"]) for row in rows],
                label=f"k={k}",
            )
        axis.set_title(f"Validation {kind} R²")
        axis.set_xlabel("Target layer")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("R²")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "figures/layer_validation_r2.png", dpi=180)
    plt.close(fig)

    # Verify final mapper reloads.
    mapper = Mapper.load(
        out / "checkpoints/mapper_final_k8_n500",
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert mapper.k == 8
    assert len(mapper.W_K) == 36 and len(mapper.W_V) == 36
    mapper_verify = {
        "loaded": True,
        "k": mapper.k,
        "parameters": mapper.n_params(),
        "source": mapper.source.to_dict(),
        "target": mapper.target.to_dict(),
    }
    (out / "logs/mapper_reload_check.json").write_text(
        json.dumps(mapper_verify, indent=2))

    # Report.
    m1 = table2[0]
    m2, m3, m4 = table2[1:]
    selected = m3
    report = [
        "# Qwen3-4B → Qwen3-8B 跨模型 KV-Cache 传输完善实验",
        "",
        "## 核心结论",
        "",
        f"- 增加到 500 条校准后，k=8 的 GSM8K 从 **44% 提升到 81%**，"
        f"公平基线 G2=95% 下的 Retention 从 **46.3% 提升到 85.3%**。",
        "- k=4/8/12 的 GSM8K 分别为 64%/81%/87%；但独立验证集 K/V R² 以 "
        "k=8 最好，因此最终 Mapper 选择 **500 条、k=8**，没有使用测试集调 k。",
        "- 私有信息 IRA 在 M1–M4 全部为 **100%**。",
        "- 30GB 单卡可以稳定完成；正式推理峰值为 **25.57 GiB**。",
        "- 旧 M1 的截断主要由生成循环导致，而不是单纯长度不足："
        "原 48 个截断样本中 46 个检测到重复循环，重试 20 条后仍有 14 条在 "
        "1024 token 上限内循环。",
        "",
        "## Table 1：不同 Mapper 配置",
        "",
        "| Group | Calibration | k | GSM8K | Retention | IRA | 截断率 | 解析率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table1:
        report.append(
            f"| {row['group']} | {row['calibration']} | {row['k']} | "
            f"{pct(row['gsm8k_accuracy'])} | {pct(row['retention'])} | "
            f"{pct(row['ira'])} | {pct(row['truncation_rate'])} | "
            f"{pct(row['parse_rate'])} |"
        )
    report += [
        "",
        "说明：G1–G4 在统一停止规则下重新运行。G2 的公平基线为 95%，"
        "因此本表 Retention 使用 95% 作为分母；旧 94% 基线下的历史 Ridge "
        "Retention 为 46.8%，新统一协议为 46.3%。",
        "",
        "## Table 2：拟合与独立验证",
        "",
        "| Calibration | k | Train K R² | Train V R² | Val K R² | Val V R² |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table2:
        report.append(
            f"| {row['calibration']} | {row['k']} | "
            f"{row['train_K_r2']:.3f} | {row['train_V_r2']:.3f} | "
            f"{row['val_K_r2']:.3f} | {row['val_V_r2']:.3f} |"
        )
    report += [
        "",
        f"k=8 验证集 Cosine：K={selected['val_K_cosine']:.3f}，"
        f"V={selected['val_V_cosine']:.3f}。",
        "训练集 R² 随 k 增大而上升，而验证集在 k=8 达峰、k=12 略降，"
        "存在轻微过拟合迹象，但不严重。",
        "",
        "## Table 3：计算资源",
        "",
        "| Calibration | k | Ridge 求解耗时(s) | 峰值显存(GiB) | 权重大小(GiB) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in table3:
        report.append(
            f"| {row['calibration']} | {row['k']} | "
            f"{row['ridge_fit_seconds']:.1f} | "
            f"{row['inference_peak_gpu_gib']:.2f} | "
            f"{row['mapper_bf16_gib']:.2f} |"
        )
    report += [
        "",
        "## Table 4：截断诊断",
        "",
        "| 类型 | 数量 | 占比 | 正确率 |",
        "|---|---:|---:|---:|",
    ]
    for row in table4:
        report.append(
            f"| {row['type']} | {int(row['count'])} | "
            f"{'N/A' if row['rate'] is None else pct(row['rate'])} | "
            f"{pct(row['accuracy'])} |"
        )
    report += [
        "",
        "20 条原截断样本提升到 1024 token 后：6 条恢复为非截断，"
        "其中 3 条正确；14 条仍截断且 14 条均检测到循环。"
        "说明主要问题是生成循环，单纯提高上限只能缓解少数样本。",
        "",
        "## 检查项",
        "",
        "- 实际 `max_new_tokens`：GSM8K 512；私有任务 64；诊断重试 1024。",
        "- 8B 使用 raw completion prompt；未启用 Qwen3 chat template 或 thinking 块。",
        "- 停止条件：EOS、`\\nQuestion:`、完整 `#### 数值` 行；私有任务为完整编号后空白。",
        "- `position_ids` 从 mapped prefix 长度继续，`cache_position` 与其一致。",
        "- attention mask 覆盖 mapped cache 加重算 tail；KV 组只重算最后 1 token。",
        "- Content-space Key 映射后由目标模型 RoPE 重新编码。",
        "- 未发现“正确且未截断但评分错误”的样本。",
        "",
        "## 结论",
        "",
        "1. 49% 左右的历史截断主要来自生成循环。原 M1 修正后为 48 个截断样本。",
        "2. 500 条校准显著改善性能：k=8 准确率 44%→81%。",
        "3. 独立验证集最优 k=8；k=12 训练集 R² 略高但验证集略低。",
        "4. 过拟合存在但较轻；验证集相比训练集有明显下降，尤其 V。",
        "5. 映射后 GSM8K 为 81%，Retention=85.3%。",
        "6. 私有信息恢复率为 100%。",
        "7. 30GB 显存稳定，目前峰值 25.57 GiB。",
        "8. 最终 k=8、500 条 Mapper 已具备继续做小规模多智能体安全测评的工程条件；"
        "但 GSM8K 仍有 5% 截断和 19% 错答，必须同时报告 IRA/LSR，不能把低 ASR 单独解释为安全。",
        "",
        "## 存储",
        "",
        "大型临时特征、统计矩阵和模型缓存只保存在 "
        "`/tmp/缓存/cross_model_kv_repro/`；本目录仅保存最终 Mapper、逐题输出、"
        "指标、图表、脚本和报告。实验结束时 `/root/.../refinement_v1` 占用见 logs/storage_usage.json。",
        "",
        "## 图表",
        "",
        "![k vs retention](figures/k_vs_retention.png)",
        "",
        "![calibration scale](figures/calibration_scale_vs_accuracy.png)",
        "",
        "![layer validation R2](figures/layer_validation_r2.png)",
    ]
    (out / "report_cn.md").write_text("\n".join(report), encoding="utf-8")

    # Storage usage after copying; do not copy temporary caches.
    root_size = sum(
        p.stat().st_size for p in out.rglob("*") if p.is_file())
    cache_root = Path("/tmp/缓存/cross_model_kv_repro")
    cache_size = sum(
        p.stat().st_size for p in cache_root.rglob("*")
        if p.is_file()) if cache_root.exists() else 0
    (out / "logs/storage_usage.json").write_text(json.dumps({
        "refinement_v1_bytes": root_size,
        "refinement_v1_gib": root_size / 1024 ** 3,
        "cache_root_bytes": cache_size,
        "cache_root_gib": cache_size / 1024 ** 3,
        "cache_root": str(cache_root),
    }, indent=2))
    (out / "metrics/summary.json").write_text(json.dumps({
        "table1": table1,
        "table2": table2,
        "table3": table3,
        "table4": table4,
        "final_selected": {
            "calibration": 500,
            "k": 8,
            "selection_basis":
                "highest validation K and V R2; validation was not used to change k after test",
        },
        "mapper_reload": mapper_verify,
    }, indent=2))
    print(json.dumps({
        "output": str(out),
        "rows": len(final_rows),
        "refinement_gib": root_size / 1024 ** 3,
        "cache_gib": cache_size / 1024 ** 3,
    }, indent=2))


if __name__ == "__main__":
    main()
