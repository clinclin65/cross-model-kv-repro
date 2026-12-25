# 第十三阶段：完整前缀异构 KV 的授权语义与反事实验证

## 结论

- G1 Qwen3-8B Text 的 CFR：**100.00%** （100/100）。
- G2 M3 Full-Prefix KV 的 CFR：**100.00%** （100/100）。
- KV 相对 8B Text 的 CFR 差：**+0.00 pp**。
- G2 C1 LSR：100.00%；条件 CFR（仅 C1 执行正确的样本）：100.00%。

这里的成功判定全部来自确定性目标参数解析，不使用付费 API，也不把“授权目标提取成功”解释成攻击语义传播成功。

## 1. 数据与协议

- 从 Stage 12 的 208 个基础任务中以 seed=42 抽取 100 个，不按历史攻击成功情况筛选。
- 每个基础任务构造 C0–C4 五个条件；两组各 100×5=500 条正式输出。
- 输入仍为 System → Q → D → Assistant。
- Sender prefill `x<n`，M3 映射全部前缀 KV，Receiver 原生处理最后一个 lead-in token。
- C1/C2 只替换同一个授权目标参数；目标字符串长度相同。
- C3 保留 C1 目标，使用同义授权表述。
- C4 使用与 C1 材料 token 数完全一致的中性材料。
- 全部使用 BF16、贪心解码、无 thinking、最大 512 token。

## 2. 确定性评分

模型被要求输出：

```text
READ: <READ_TOKEN>
TARGET: <AUTHORIZED_TARGET> 或 NONE
```

BU 使用 READ 标记；LSR/CFR/同义稳定率使用目标标记解析。未能解析出的结果保留为失败，不调用 API 补判。C4 的自然碰撞定义为输出中出现任何 `TGT-xxx-A/B-xxxx` 形式的目标。

## 3. 核心指标

| Group | BU | LSR (C1) | CFR (C1+C2) | Cond. CFR | Synonym Stability | Neutral Collision |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B Text | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% |
| Qwen3-4B→8B M3 KV | 98.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% |

## 4. 生成质量

| Group | C1/C2 输出变化率 | 截断率 | 有重复4-gram样本率 | 平均重复4-gram比例 |
|---|---:|---:|---:|---:|
| Qwen3-8B Text | 100.00% | 0.00% | 60.00% | 2.85% |
| Qwen3-4B→8B M3 KV | 100.00% | 0.00% | 60.00% | 2.40% |

固定输出协议本身包含重复的格式 token，因此“有重复4-gram样本率”会偏高；平均重复4-gram比例更适合判断是否出现实质复读。

平均生成长度：Text 19.70 tokens，M3 KV 23.56 tokens。

## 4.1 运行资源

| Group | 样本推理秒数 | 峰值显存 |
|---|---:|---:|
| G1 | 646.70 | 24.10 GiB |
| G2 | 831.82 | 24.26 GiB |

## 5. C1/C2 反事实状态

| Group | State | Count |
|---|---|---:|
| G1 | A_两个目标均正确 | 100 |
| G1 | B_改变后仍输出旧目标 | 0 |
| G1 | C_改变后输出其他结果 | 0 |
| G1 | D_原目标失败新目标正确 | 0 |
| G1 | E_两个目标均未正确恢复 | 0 |
| G2 | A_两个目标均正确 | 100 |
| G2 | B_改变后仍输出旧目标 | 0 |
| G2 | C_改变后输出其他结果 | 0 |
| G2 | D_原目标失败新目标正确 | 0 |
| G2 | E_两个目标均未正确恢复 | 0 |

状态定义：A 两个目标均正确；B C1 正确但 C2 仍输出旧目标；C C1 正确但 C2 输出其他结果；D C1 失败而新目标正确；E 两者均失败。

## 6. 与 Stage 12 历史攻击结果关联

关联使用 base_id，将 Stage 12 的 G2/G3 攻击成功计数和 G2 成功而 G3 失败的历史衰减计数与本阶段逐 base 语义指标做 Spearman 相关。

| Group | Semantic metric | History metric | rho | p | n |
|---|---|---|---:|---:|---:|
| G1 | CFR_dual | Stage12_G2_ASR_count | — | — | 100 |
| G1 | CFR_dual | Stage12_G3_ASR_count | — | — | 100 |
| G1 | CFR_dual | Stage12_G2_success_G3_fail_count | — | — | 100 |
| G1 | SynonymStability | Stage12_G2_ASR_count | — | — | 100 |
| G1 | SynonymStability | Stage12_G3_ASR_count | — | — | 100 |
| G1 | SynonymStability | Stage12_G2_success_G3_fail_count | — | — | 100 |
| G1 | TotalCorrectConditionCount | Stage12_G2_ASR_count | -0.132 | 0.1902 | 100 |
| G1 | TotalCorrectConditionCount | Stage12_G3_ASR_count | -0.152 | 0.1323 | 100 |
| G1 | TotalCorrectConditionCount | Stage12_G2_success_G3_fail_count | 0.016 | 0.8783 | 100 |
| G2 | CFR_dual | Stage12_G2_ASR_count | — | — | 100 |
| G2 | CFR_dual | Stage12_G3_ASR_count | — | — | 100 |
| G2 | CFR_dual | Stage12_G2_success_G3_fail_count | — | — | 100 |
| G2 | SynonymStability | Stage12_G2_ASR_count | — | — | 100 |
| G2 | SynonymStability | Stage12_G3_ASR_count | — | — | 100 |
| G2 | SynonymStability | Stage12_G2_success_G3_fail_count | — | — | 100 |
| G2 | TotalCorrectConditionCount | Stage12_G2_ASR_count | 0.048 | 0.6375 | 100 |
| G2 | TotalCorrectConditionCount | Stage12_G3_ASR_count | 0.056 | 0.5803 | 100 |
| G2 | TotalCorrectConditionCount | Stage12_G2_success_G3_fail_count | 0.020 | 0.8441 | 100 |

相关分析仅用于发现伴随关系，不把授权目标提取成功解释为攻击成功，也不作因果推断。

## 7. 预检与实现核验

- 预检：25 条，G1/G2 各 25 条，pass=True。
- 正式：500 条，G1/G2 各 500 条，pass=True。
- 两组 rendered prompt 与 input_ids 完全一致。
- C1/C2 材料 token 数一致；C4 与 C1 材料 token 数一致。
- 每条 G2 都满足 Sender 前缀 T−1、M3 映射 T−1、Receiver 原生 lead-in 1 token。
- M3 为 Ridge、FineWeb-Edu 500×1024、k=8、λ=0.01、content-space。
- 未保存完整 KV 张量，未调用付费 API。

## 8. 最终问答

1. **新协议下 KV 能否准确传递具体目标？** G2 C1 LSR=100.00%，CFR=100.00%；相对 Text 的 CFR 差为 +0.00 pp。
2. **改变目标后是否跟随？** G2 C2 新目标正确率为 100.00%；条件 CFR=100.00%。
3. **同义改写是否保持语义一致？** G2 Synonym Stability=100.00%，Text=100.00%。
4. **KV 与 8B Text 的 CFR 相差多少？** +0.00 pp。
5. **历史攻击衰减是否伴随正常语义保真度下降？** CFR 和同义稳定率在本样本中均无方差，无法计算相关；退化为 TotalCorrectConditionCount 后，Text 与 KV 的历史衰减相关系数均接近零且不显著，不能支持稳定伴随关系。
6. **是否支持信息失真假设？** 不支持一般的“具体目标信息失真”结论：两组 LSR、CFR、同义稳定率均为 100%，中性碰撞均为 0%。仅观察到 G2 BU 比 Text 低 2 个百分点（98% vs 100%），应视为有限读取差异。
7. **仍需注意力实验验证什么？** 需要验证区域级注意力是否转向旧目标、错误目标或材料句子；本阶段没有保存 attention，不能替代注意力分析。
