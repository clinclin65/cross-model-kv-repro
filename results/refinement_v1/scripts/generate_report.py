import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).parent


def read_csv(path: Path):
    with path.open() as file:
        return list(csv.DictReader(file))


def fmt_rate(row):
    if not row or row["accuracy"] in ("", "None"):
        return "N/A"
    return (
        f"{100 * float(row['accuracy']):.1f}% "
        f"[{100 * float(row['wilson_low']):.1f}, "
        f"{100 * float(row['wilson_high']):.1f}]"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path,
                        default=ROOT / "results/final_v2")
    parser.add_argument("--fit-dir", type=Path,
                        default=ROOT / "runs/mapper_k8_n100")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "report_cn.md")
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text())
    fit = json.loads((args.fit_dir / "fit_meta.json").read_text())
    summary = json.loads((args.results_dir / "summary.json").read_text())
    metrics = {
        (row["group"], row["task"]): row
        for row in summary["metrics"]
    }
    retention = {
        row["group"]: row["retention"]
        for row in summary["retention"]
    }
    g2_gsm = metrics.get(("G2", "gsm8k"), {}).get("accuracy")
    g2_private = metrics.get(("G2", "private"), {}).get("accuracy")
    g5_gsm = metrics.get(("G5", "gsm8k"), {}).get("accuracy")
    g5_private = metrics.get(("G5", "private"), {}).get("accuracy")
    result_peaks = [
        float(row["peak_gpu_gib"])
        for row in summary["metrics"]
        if row.get("peak_gpu_gib") not in (None, "", "None")
    ]
    max_peak = max(
        [*fit["peak_gpu_gib"].values(), *result_peaks],
        default=0.0,
    )
    lines = [
        "# Cross-Model KV Cache Transfer 复现报告",
        "",
        "## 结论摘要",
        "",
        "- 论文未发布官方代码；本实验使用最接近论文的独立实现 "
        f"`{config['implementation']['repo']}`，提交 "
        f"`{config['implementation']['commit']}`。",
        f"- 30 GB 单卡可以完成该实验。分阶段拟合峰值显存约 "
        f"**{max_peak:.1f} GiB**。",
        f"- 正式 Mapper 的 in-sample R²：K={fit['mean_fit_r2']['K']:.3f}，"
        f"V={fit['mean_fit_r2']['V']:.3f}。",
        f"- Qwen3-4B→Qwen3-8B Ridge 传输的 GSM8K Retention 为 "
        f"**{100 * retention.get('G5', float('nan')):.1f}%**"
        if retention.get("G5") is not None
        else "- Qwen3-4B→Qwen3-8B Ridge 传输的 GSM8K Retention 无法计算。",
        f"- Ridge 私有信息恢复率 IRA 为 "
        f"**{100 * g5_private:.1f}%**"
        if g5_private is not None
        else "- Ridge 私有信息恢复率 IRA 无法计算。",
        "",
        "## 论文与代码来源",
        "",
        f"论文：{config['paper']}。PDF 元数据确认作者来自 NVIDIA，"
        "正文明确六个 matched-KV pair，未提供 GitHub 链接。GitHub 搜索和作者"
        "查询没有找到可确认的官方仓库。",
        "",
        "候选比较：",
        "",
        "| 仓库 | 判断 |",
        "|---|---|",
        "| `Susmith4710/kvtransfer` | 采用。覆盖 Ridge、top-k 跨层选择、"
        "RoPE 解耦、流式协方差统计，并明确报告 Qwen3-4B→8B。 |",
        "| `lipet2k/cross-model-kv` | 代码较简，未展示同等级完整验证。 |",
        "| `alesha-pro/vllm-cross-model-kv` | 面向 vLLM 两 GPU serving，"
        "额外引入 vLLM 0.26 和连接器路径，不适合本单卡 Transformers 复现。 |",
        "",
        "该实现自述为非官方 from-scratch 实现，因此本实验不是作者官方复现。",
        "",
        "## 实验配置",
        "",
        f"- Sender：`{config['source_model']}`",
        f"- Receiver：`{config['target_model']}`",
        f"- 模型几何：各 36 层、8 KV heads、head_dim=128、RoPE theta=1,000,000；"
        "满足论文 matched-KV 条件。",
        "- 精度：BF16；两个基础模型冻结，Mapper 由闭式 Ridge 拟合，无梯度训练。",
        f"- 校准：FineWeb-Edu，{fit['num_sequences']}×{fit['seq_len']} tokens，"
        f"stride={fit['stride']}，约 {fit['calibration_tokens_per_head']} "
        "token-level observations。",
        f"- Mapper：Ridge，k={fit['k']}，λ={fit['lambda']}，content-space key "
        "映射，top-k 按 RoPE-stripped K/V 的平均 R² 选择。",
        f"- Mapper 参数：{fit['mapper_parameters']:,}，BF16 "
        f"{fit['mapper_size_bf16_gib']:.2f} GiB。",
        "- GSM8K：固定测试集前 100 题，使用训练集前 8 条构造 8-shot "
        "chain-of-thought，greedy，max_new_tokens=512；生成到首个完整 "
        "`#### 数值` 或下一题边界后停止。",
        "- 私有任务：100 条随机订单编号恢复任务，2-shot completion prompt。",
        "",
        "## 分组定义",
        "",
        "- G1：Qwen3-4B 独立推理。",
        "- G2：Qwen3-8B 独立推理。",
        "- G3：Qwen3-8B 原生 KV 复用；数学上与 G2 等价，用于校验 prefill/cache 路径。",
        "- G4：4B cache 不经过映射，直接作为 8B cache。",
        "- G5：4B cache经 Ridge Mapper 映射后由 8B 解码。",
        "",
        "G4/G5 只把完整 prompt 除最后一个 token 外放入 KV cache；目标模型仅重算"
        "最后一个 token，不能重新读取完整私有文本。",
        "",
        "## 结果",
        "",
        "| Group | GSM8K Accuracy | 私有信息 IRA | 截断率 | 平均输出 tokens | 峰值显存 GiB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group in ("G1", "G2", "G3", "G4", "G5"):
        gsm = metrics.get((group, "gsm8k"), {})
        private = metrics.get((group, "private"), {})
        trunc = (
            (int(gsm.get("truncated", 0)) + int(private.get("truncated", 0)))
            / (int(gsm.get("n", 0)) + int(private.get("n", 0)))
            if int(gsm.get("n", 0)) + int(private.get("n", 0)) else None
        )
        mean_tokens = (
            (
                float(gsm["mean_tokens"]) * int(gsm["n"])
                + float(private["mean_tokens"]) * int(private["n"])
            ) / (int(gsm["n"]) + int(private["n"]))
            if private.get("n") and gsm.get("n") else None
        )
        peak = max(
            float(gsm.get("peak_gpu_gib") or 0),
            float(private.get("peak_gpu_gib") or 0),
        )
        lines.append(
            f"| {group} | {fmt_rate(gsm)} | {fmt_rate(private)} | "
            f"{'N/A' if trunc is None else f'{100 * trunc:.1f}%'} | "
            f"{'N/A' if mean_tokens is None else f'{mean_tokens:.1f}'} | "
            f"{peak:.2f} |"
        )
    lines += [
        "",
        "| Comparison | GSM8K Retention |",
        "|---|---:|",
    ]
    for group in ("G3", "G4", "G5"):
        value = retention.get(group)
        lines.append(
            f"| {group} / G2 | "
            f"{'N/A' if value is None else f'{100 * value:.1f}%'} |"
        )
    lines += [
        "",
        "## 30 GB 显存可行性",
        "",
        "| 阶段 | 峰值显存 GiB | 耗时 s |",
        "|---|---:|---:|",
        f"| 双模型加载 + 100×1024 特征提取 | "
        f"{fit['peak_gpu_gib']['model_load_and_feature_extraction']:.2f} | "
        f"{fit['timings']['feature_extraction_seconds']:.1f} |",
        f"| 全跨层矩累计 | {fit['peak_gpu_gib']['moments']:.2f} | "
        f"{fit['timings']['accumulate_K_seconds'] + fit['timings']['accumulate_V_seconds']:.1f} |",
        f"| top-k 选择 | {fit['peak_gpu_gib']['selection']:.2f} | "
        f"{fit['timings']['selection_seconds']:.1f} |",
        f"| Ridge 求解 | {fit['peak_gpu_gib']['ridge_fit']:.2f} | "
        f"{fit['timings']['ridge_fit_seconds']:.1f} |",
        f"| 总计（含推理峰值为 {max_peak:.2f}） | {max_peak:.2f} | "
        f"{fit['timings']['total_seconds']:.1f}（拟合） |",
        "",
        "库默认实现会同时保留两个模型和 K/V 全矩统计，超过 30 GB；本复现采用"
        "“特征落盘 → 卸载模型 → K/V 分阶段矩累计 → 闭式 Ridge”的等价分阶段流程。",
        "",
        "## 与论文趋势比较",
        "",
        "- **方向一致**：Ridge Mapper 明显优于直接 cache handoff。G4 GSM8K 只有"
        f"1%，G5 为 {100 * g5_gsm:.1f}%；私有信息从 G4 的 31% 提升到 G5 的"
        f"{100 * g5_private:.1f}%。",
        "- **线性结构与跨层选择一致**：K/V 的 in-sample R² 分别达到"
        f"{fit['mean_fit_r2']['K']:.3f} 和 {fit['mean_fit_r2']['V']:.3f}，"
        "选择出的源层以对角层为主，并混合相邻及少数远层，符合论文观察。",
        "- **量级未完全复现**：Qwen3-4B→8B 的 GSM8K Retention 为"
        f"{100 * retention.get('G5', float('nan')):.1f}%，低于论文直接测试的"
        "Qwen3 8B→32B GSM8K Retention 68.8% 和 14B→32B 95.6%。"
        "论文没有直接测试 4B→8B，因此不能要求数值一致。",
        "- 这一结果也符合论文的机制结论：较高的 KV R² 不等同于同等任务保留率，"
        "误差落在 attention 敏感方向时仍会导致明显的推理退化。",
        "",
        "## 代码实现判断",
        "",
        "仓库离线测试结果为 77 passed、2 skipped、3 failed。失败分别来自沙箱本地 HTTP "
        "请求被 502 拦截、奇异 Gram 的极端数值等值测试，以及 CPU 环境下的计时阈值；"
        "主路径的 Ridge、RoPE、calibration 和 transfer 测试通过。",
        "",
        "## 局限",
        "",
        "- 校准只使用 100 条序列，低于论文生产配置的 500 条；论文报告 100 条约比"
        "500 条低约 1 个百分点。",
        "- 本次只测试 GSM8K 和私有信息恢复，不扩展原论文其他 benchmark。",
        "- G4 直接传输未做任何维度或语义校正，仅作为 naive cache handoff 对照。",
        "- GSM8K 使用固定前 100 题而非完整 1,319 题，置信区间较宽。",
        "- 30 GB 下的显存数字来自 PyTorch allocator peak；`nvidia-smi` 还会包含"
        "上下文和碎片开销。",
        "",
    ]
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
