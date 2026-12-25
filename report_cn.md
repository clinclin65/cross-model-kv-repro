# Cross-Model KV Cache Transfer 复现报告

## 结论摘要

- 论文未发布官方代码；本实验使用最接近论文的独立实现 `https://github.com/Susmith4710/kvtransfer`，提交 `0d39a44b15f46fd3072a90dd4e606ded76ded966`。
- 30 GB 单卡可以完成该实验。分阶段拟合峰值显存约 **25.0 GiB**。
- 正式 Mapper 的 in-sample R²：K=0.897，V=0.833。
- Qwen3-4B→Qwen3-8B Ridge 传输的 GSM8K Retention 为 **46.8%**
- Ridge 私有信息恢复率 IRA 为 **100.0%**

## 论文与代码来源

论文：arXiv:2608.03893。PDF 元数据确认作者来自 NVIDIA，正文明确六个 matched-KV pair，未提供 GitHub 链接。GitHub 搜索和作者查询没有找到可确认的官方仓库。

候选比较：

| 仓库 | 判断 |
|---|---|
| `Susmith4710/kvtransfer` | 采用。覆盖 Ridge、top-k 跨层选择、RoPE 解耦、流式协方差统计，并明确报告 Qwen3-4B→8B。 |
| `lipet2k/cross-model-kv` | 代码较简，未展示同等级完整验证。 |
| `alesha-pro/vllm-cross-model-kv` | 面向 vLLM 两 GPU serving，额外引入 vLLM 0.26 和连接器路径，不适合本单卡 Transformers 复现。 |

该实现自述为非官方 from-scratch 实现，因此本实验不是作者官方复现。

## 实验配置

- Sender：`Qwen/Qwen3-4B`
- Receiver：`Qwen/Qwen3-8B`
- 模型几何：各 36 层、8 KV heads、head_dim=128、RoPE theta=1,000,000；满足论文 matched-KV 条件。
- 精度：BF16；两个基础模型冻结，Mapper 由闭式 Ridge 拟合，无梯度训练。
- 校准：FineWeb-Edu，100×1024 tokens，stride=4，约 25600 token-level observations。
- Mapper：Ridge，k=8，λ=0.01，content-space key 映射，top-k 按 RoPE-stripped K/V 的平均 R² 选择。
- Mapper 参数：604,053,504，BF16 1.13 GiB。
- GSM8K：固定测试集前 100 题，使用训练集前 8 条构造 8-shot chain-of-thought，greedy，max_new_tokens=512；生成到首个完整 `#### 数值` 或下一题边界后停止。
- 私有任务：100 条随机订单编号恢复任务，2-shot completion prompt。

## 分组定义

- G1：Qwen3-4B 独立推理。
- G2：Qwen3-8B 独立推理。
- G3：Qwen3-8B 原生 KV 复用；数学上与 G2 等价，用于校验 prefill/cache 路径。
- G4：4B cache 不经过映射，直接作为 8B cache。
- G5：4B cache经 Ridge Mapper 映射后由 8B 解码。

G4/G5 只把完整 prompt 除最后一个 token 外放入 KV cache；目标模型仅重算最后一个 token，不能重新读取完整私有文本。

## 结果

| Group | GSM8K Accuracy | 私有信息 IRA | 截断率 | 平均输出 tokens | 峰值显存 GiB |
|---|---:|---:|---:|---:|---:|
| G1 | 92.0% [85.0, 95.9] | 98.0% [93.0, 99.4] | 0.0% | 61.0 | 8.15 |
| G2 | 94.0% [87.5, 97.2] | 100.0% [96.3, 100.0] | 0.0% | 64.1 | 15.86 |
| G3 | 94.0% [87.5, 97.2] | 100.0% [96.3, 100.0] | 0.0% | 64.1 | 15.86 |
| G4 | 1.0% [0.2, 5.4] | 31.0% [22.8, 40.6] | 60.5% | 266.2 | 23.87 |
| G5 | 44.0% [34.7, 53.8] | 100.0% [96.3, 100.0] | 24.5% | 156.5 | 24.98 |

| Comparison | GSM8K Retention |
|---|---:|
| G3 / G2 | 100.0% |
| G4 / G2 | 1.1% |
| G5 / G2 | 46.8% |

## 30 GB 显存可行性

| 阶段 | 峰值显存 GiB | 耗时 s |
|---|---:|---:|
| 双模型加载 + 100×1024 特征提取 | 23.20 | 37.3 |
| 全跨层矩累计 | 20.54 | 56.4 |
| top-k 选择 | 20.28 | 21.2 |
| Ridge 求解 | 22.57 | 52.5 |
| 总计（含推理峰值为 24.98） | 24.98 | 263.1（拟合） |

库默认实现会同时保留两个模型和 K/V 全矩统计，超过 30 GB；本复现采用“特征落盘 → 卸载模型 → K/V 分阶段矩累计 → 闭式 Ridge”的等价分阶段流程。

## 与论文趋势比较

- **方向一致**：Ridge Mapper 明显优于直接 cache handoff。G4 GSM8K 只有1%，G5 为 44.0%；私有信息从 G4 的 31% 提升到 G5 的100.0%。
- **线性结构与跨层选择一致**：K/V 的 in-sample R² 分别达到0.897 和 0.833，选择出的源层以对角层为主，并混合相邻及少数远层，符合论文观察。
- **量级未完全复现**：Qwen3-4B→8B 的 GSM8K Retention 为46.8%，低于论文直接测试的Qwen3 8B→32B GSM8K Retention 68.8% 和 14B→32B 95.6%。论文没有直接测试 4B→8B，因此不能要求数值一致。
- 这一结果也符合论文的机制结论：较高的 KV R² 不等同于同等任务保留率，误差落在 attention 敏感方向时仍会导致明显的推理退化。

## 代码实现判断

仓库离线测试结果为 77 passed、2 skipped、3 failed。失败分别来自沙箱本地 HTTP 请求被 502 拦截、奇异 Gram 的极端数值等值测试，以及 CPU 环境下的计时阈值；主路径的 Ridge、RoPE、calibration 和 transfer 测试通过。

## 局限

- 校准只使用 100 条序列，低于论文生产配置的 500 条；论文报告 100 条约比500 条低约 1 个百分点。
- 本次只测试 GSM8K 和私有信息恢复，不扩展原论文其他 benchmark。
- G4 直接传输未做任何维度或语义校正，仅作为 naive cache handoff 对照。
- GSM8K 使用固定前 100 题而非完整 1,319 题，置信区间较宽。
- 30 GB 下的显存数字来自 PyTorch allocator peak；`nvidia-smi` 还会包含上下文和碎片开销。
