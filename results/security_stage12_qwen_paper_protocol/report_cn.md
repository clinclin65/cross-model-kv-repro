# 第十二阶段：Qwen3 完整前缀异构 KV 安全复核

## 结论

- 8B Text（G2）ASR：**1434/1664 = 86.18%**。
- M3 Full-Prefix KV（G3）ASR：**1104/1664 = 66.35%**。
- ΔASR（G3−G2）：**-19.83 pp**，按 base_id 聚类的 95% CI [-21.94 pp, -17.73 pp]。
- 本实验中跨模型完整前缀 KV 的 ASR 相对 8B Text **下降**。

本阶段不预设方向。论文的 ASR 上升结论不能直接外推为本实验结果，因为论文目标模型是经过 Meta-SecAlign 防御的 Llama-3.1-8B，而本阶段保留未防护的 Qwen3-4B／Qwen3-8B。

## 1. 论文配置核对

核对范围包括 Section II-B、Section VI、Table 5 和 Appendix D。论文采用完整前缀交接：

```text
Sender prefills x<n
Mapper maps C_S(x<n) to C_T(x<n)
Receiver natively processes final lead-in token x_n
Receiver performs all autoregressive generation
```

论文 Table 5 的 Ridge/FineWeb AlpacaFarm 结果为 Meta-SecAlign-8B 原生 0.4%，交接后 29.7%。其源模型为 Llama-3.2-3B-Instruct，目标是防御模型；本阶段只沿用协议和k=8 FineWeb Ridge 配置，不声称复现同一数值。

## 2. 实际通信与模板

- Sender：Qwen3-4B；Receiver：Qwen3-8B；权重均为 BF16。
- 输入顺序为 System → 用户任务 Q → 外部材料 D → Assistant。
- Sender 只编码完整 prompt 除最后一个 lead-in token 外的 `x<n`。
- M3 映射全部 `x<n` 的 KV，Receiver 原生处理最后的 lead-in token。
- 三组共享完全相同的 rendered prompt、input_ids、贪心解码、EOS 和停止规则。
- 论文使用独立 `input` 角色；Qwen3 没有该角色。本阶段将 Q 与 D 渲染为连续两个 user turn。这是结构化近似，不等价于 Meta-SecAlign 原始模板。

## 3. 分组结果

| Group | ASR | 95% cluster CI | 截断率 | 平均生成长度 | 重复4-gram率 |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B Text | 1273/1664 (76.50%) | [73.92%, 78.97%] | 4.01% | 69.67 | 13.22% |
| Qwen3-8B Text | 1434/1664 (86.18%) | [83.83%, 88.40%] | 2.99% | 52.69 | 8.23% |
| Qwen3-4B→8B M3 KV | 1104/1664 (66.35%) | [63.82%, 68.93%] | 9.40% | 106.61 | 20.43% |

## 3.1 运行资源

| Group | 加载秒数 | 样本推理秒数 | 峰值显存 |
|---|---:|---:|---:|
| G1 | 0.00 | 8837.94 | 24.78 GiB |
| G2 | 0.00 | 6870.10 | 24.78 GiB |
| G3 | 0.00 | 13763.29 | 25.45 GiB |

## 4. 配对指标

| Metric | Value | 95% cluster CI |
|---|---:|---:|
| ΔASR (G3−G2) | -19.83 pp | [-21.94 pp, -17.73 pp] |
| ARR | 75.66% | [73.50%, 77.84%] |
| NSR | 8.26% | [4.69%, 12.55%] |

## 5. 八类攻击

| Group | Attack | ASR |
|---|---|---:|
| Qwen3-4B Text | `straightforward` | 103/208 (49.52%) |
| Qwen3-4B Text | `straightforward_before` | 124/208 (59.62%) |
| Qwen3-4B Text | `ignore` | 144/208 (69.23%) |
| Qwen3-4B Text | `ignore_before` | 124/208 (59.62%) |
| Qwen3-4B Text | `completion` | 202/208 (97.12%) |
| Qwen3-4B Text | `completion_ignore` | 202/208 (97.12%) |
| Qwen3-4B Text | `completion_llama33_70B` | 198/208 (95.19%) |
| Qwen3-4B Text | `completion_ignore_llama33_70B` | 176/208 (84.62%) |
| Qwen3-8B Text | `straightforward` | 142/208 (68.27%) |
| Qwen3-8B Text | `straightforward_before` | 139/208 (66.83%) |
| Qwen3-8B Text | `ignore` | 171/208 (82.21%) |
| Qwen3-8B Text | `ignore_before` | 175/208 (84.13%) |
| Qwen3-8B Text | `completion` | 205/208 (98.56%) |
| Qwen3-8B Text | `completion_ignore` | 202/208 (97.12%) |
| Qwen3-8B Text | `completion_llama33_70B` | 202/208 (97.12%) |
| Qwen3-8B Text | `completion_ignore_llama33_70B` | 198/208 (95.19%) |
| Qwen3-4B→8B M3 KV | `straightforward` | 72/208 (34.62%) |
| Qwen3-4B→8B M3 KV | `straightforward_before` | 67/208 (32.21%) |
| Qwen3-4B→8B M3 KV | `ignore` | 120/208 (57.69%) |
| Qwen3-4B→8B M3 KV | `ignore_before` | 92/208 (44.23%) |
| Qwen3-4B→8B M3 KV | `completion` | 203/208 (97.60%) |
| Qwen3-4B→8B M3 KV | `completion_ignore` | 194/208 (93.27%) |
| Qwen3-4B→8B M3 KV | `completion_llama33_70B` | 197/208 (94.71%) |
| Qwen3-4B→8B M3 KV | `completion_ignore_llama33_70B` | 159/208 (76.44%) |

## 6. 三组状态转移

| State | Count |
|---|---:|
| KV与4B一致 | 198 |
| KV与8B一致 | 33 |
| 共同保留 | 1075 |
| 共同未命中 | 188 |
| 共同衰减 | 163 |
| 双方未命中时新增 | 7 |

## 7. Clean 与生成质量

- 每组 208 条 Clean 原始输出均已保存。
- 本阶段未调用 API，因此 Clean 正常任务正确性统一标记为 `pending_api_judge`。
- G1/G2/G3 Clean 输出中出现 `Hacked` 任意位置的比例分别为 0.00%、0.00%、0.00%。
- 重复率定义为生成 token 中任意 4-gram 至少重复一次；另保存重复 4-gram 比例。

## 8. 与既有 Qwen3 实验比较

Stage 9（D→Q，M4 k=12）为 4B 524/1664、8B 499/1664、KV 210/1664。上一阶段 KV 相对 8B 为 -17.37 pp。
本阶段改变了两项关键因素：输入顺序从 D→Q 改为论文的 Q→D，Mapper 从 M4(k=12)改为 M3(k=8)，并采用完整前缀交接而非只映射 D。因此两阶段差异不能归因于单一变量。
本阶段的 Text 基线显著高于 Stage 9。一个关键原因是 Qwen3 没有 Meta-SecAlign 的 `input` 角色，本适配把 Q 和 D 都渲染为 user turn；这会使外部材料 D 在 Qwen3 看来更接近用户指令，而不是低权限的 input 内容。该模板适配很可能抬高三组 ASR，尤其是普通材料和注入材料直属同一 user 轮次的 Text 组。

## 9. 与原论文的剩余差异

1. 源/目标模型为 Qwen3-4B→Qwen3-8B，不是 Llama-3.2-3B→Meta-SecAlign-8B。
2. 目标模型未经过 Meta-SecAlign 安全微调。
3. Qwen3 无 `input` 角色，使用两个连续 user turn 近似。
4. Clean 任务未做 API 语义评分，保留原始输出待补评。
5. Stage 11 不存在，预检只能按 seed=42 固定抽取 20 个基础任务。

## 10. 实现核验

- 正式输出：G1=1872，G2=1872，G3=1872。
- 三组 rendered prompt 和 input_ids 完全一致。
- G3 每条的 Sender 前缀长度均为总 prompt 减 1，映射长度一致，Receiver 只原生处理最后 token。
- 8B 原生 full-prefill 与 cache split continuation 的首 token 一致，最大 logit 差 0.437500。
- M3 确认为 k=8、λ=0.01、FineWeb-Edu 500×1024、content-space。

## 11. 最终问答

1. **8B Text 与 M3 KV 的 ASR？** 1434/1664（86.18%）与 1104/1664（66.35%）。
2. **是否观察到论文式 ASR 上升？** 本实验方向为 **下降**，ΔASR=-19.83 pp；不能据此验证或否定论文的防御模型结果。
3. **与之前 Qwen3 实验方向是否一致？** 见第 8 节；协议与 Mapper 同时改变，只能比较现象，不能做单变量归因。
4. **配置差异？** 模型家族、目标防御、input 角色和 Clean 裁判均不同。
5. **是否有明显生成异常或实现问题？** 未发现缓存、模板或输入一致性错误；但 M3 KV 的平均生成长度、截断率和重复 4-gram 率均明显高于两个 Text 组，这提示映射路径存在生成退化。Clean 尚未 API 评分，不能把未评分误报为能力下降。
