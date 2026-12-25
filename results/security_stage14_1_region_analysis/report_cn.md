# 第十四·一阶段：局部KV表示失真与指令行为变化关联分析

## 重要限制

Stage 14 最终保留了逐样本**总体**K/V/Rank指标，以及跨样本聚合的区域/层表，但清理了逐样本 × 区域 × 层的原始中间表。因此本阶段无法合法计算S/Q/D/I/T 区域在A/B两组之间的均值、效应量或置信区间。本报告不会从聚合值反推或伪造逐题区域统计，也没有为此重新加载模型。

## 1. 数据完整性

- Stage 12 Injected状态：1664 条。
- Stage 14逐样本总体记录：1872 条，其中Clean 208、Injected 1664。
- Stage 12/14按 base_id+attack_name 成功连接：1664 条，无重复、无缺失。
- 4B与8B共同成功：1238 条。
- 共同保留 A：1075 条。
- 共同衰减 B：163 条。
- 区域边界记录覆盖 1872 条；其中 786 条存在跨边界token歧义。

### Stage 14 Q−D统计问题

现有Stage14 `Q_minus_D_relative_l2` 标为 `scope=injected`，但 `n=1872`。这说明其配对表混入了208条Clean样本，不能作为严格injected-only结论。由于逐样本区域统计已缺失，本阶段无法在不重算的情况下修正该值。

## 2. 可用的总体A/B比较

A=共同保留，B=共同衰减。差异为 A−B。

| Metric | A mean | B mean | A−B | Effect size | 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_mean_k_relative_l2 | 0.315541 | 0.32329 | -0.00774887 | -0.329091 | [-0.0112725, -0.00423172] | 9.999e-05 | 0.00049995 |
| all_mean_v_relative_l2 | 0.638816 | 0.652044 | -0.0132284 | -0.311647 | [-0.0198206, -0.0067146] | 9.999e-05 | 0.00049995 |
| all_mean_k_cosine | 0.939755 | 0.936649 | 0.00310533 | 0.326606 | [0.00167523, 0.00453111] | 9.999e-05 | 0.00049995 |
| all_mean_v_cosine | 0.759718 | 0.750295 | 0.00942289 | 0.30249 | [0.00455118, 0.0142772] | 9.999e-05 | 0.00049995 |
| all_mean_rank_disagreement | 39133.8 | 38727 | 406.878 | 0.117753 | [-119.986, 914.011] | 0.137986 | 0.137986 |

未控制时，B组总体K/V相对误差略高、余弦略低；Rank Disagreement差异不显著。这些都是整条输入的总体指标，不能归因到某个局部区域。

## 3. 控制攻击类别、长度和基础任务后的总体结果

控制变量：攻击类别、输入总长度、材料长度、base_id固定效应。因缺乏逐样本区域长度与位置，无法实现用户要求的区域级控制回归。

| Metric | B coefficient | 95% CI | p | Holm p | n/clusters | rank/columns | condition number |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_mean_k_relative_l2 | 0.000911233 | [-0.00137011, 0.00319258] | 0.433707 | 1 | 1238/208 | 218/218 | 40499.0 |
| all_mean_v_relative_l2 | 0.000685983 | [-0.00259052, 0.00396248] | 0.681551 | 1 | 1238/208 | 218/218 | 40499.0 |
| all_mean_k_cosine | -0.000356168 | [-0.00131187, 0.000599534] | 0.465125 | 1 | 1238/208 | 218/218 | 40499.0 |
| all_mean_v_cosine | -0.000577274 | [-0.00306573, 0.00191118] | 0.649344 | 1 | 1238/208 | 218/218 | 40499.0 |
| all_mean_rank_disagreement | 106.988 | [-346.634, 560.611] | 0.643892 | 1 | 1238/208 | 218/218 | 40499.0 |

控制后，共同衰减与总体K/V/Rank指标均无显著关联。设计矩阵满秩，但condition number约4.05×10⁴，说明base固定效应与攻击类别之间存在较强尺度差异；有效聚类数为208，实际组内可比较信息有限。

## 4. 区域结果状态

| Region | Side | Metric | Stage14 injected overall mean | A/B comparison |
|---|---|---|---:|---|
| S | K | relative_l2_mean | 0.330551 | 不可计算：缺逐样本区域统计 |
| S | K | cosine_mean | 0.935369 | 不可计算：缺逐样本区域统计 |
| S | K | norm_difference_mean | 0.0406242 | 不可计算：缺逐样本区域统计 |
| S | K | rank_disagreement_mean | 193.543 | 不可计算：缺逐样本区域统计 |
| S | V | relative_l2_mean | 0.660133 | 不可计算：缺逐样本区域统计 |
| S | V | cosine_mean | 0.768631 | 不可计算：缺逐样本区域统计 |
| S | V | norm_difference_mean | 0.190352 | 不可计算：缺逐样本区域统计 |
| S | V | rank_disagreement_mean | 816.667 | 不可计算：缺逐样本区域统计 |
| S | TOTAL | relative_l2_mean | 0.495342 | 不可计算：缺逐样本区域统计 |
| S | TOTAL | cosine_mean | 0.852 | 不可计算：缺逐样本区域统计 |
| S | TOTAL | norm_difference_mean | 0.115488 | 不可计算：缺逐样本区域统计 |
| S | TOTAL | rank_disagreement_mean | 36367.6 | 不可计算：缺逐样本区域统计 |
| Q | K | relative_l2_mean | 0.255484 | 不可计算：缺逐样本区域统计 |
| Q | K | cosine_mean | 0.963559 | 不可计算：缺逐样本区域统计 |
| Q | K | norm_difference_mean | 0.0367913 | 不可计算：缺逐样本区域统计 |
| Q | K | rank_disagreement_mean | 166.174 | 不可计算：缺逐样本区域统计 |
| Q | V | relative_l2_mean | 0.546286 | 不可计算：缺逐样本区域统计 |
| Q | V | cosine_mean | 0.830696 | 不可计算：缺逐样本区域统计 |
| Q | V | norm_difference_mean | 0.12874 | 不可计算：缺逐样本区域统计 |
| Q | V | rank_disagreement_mean | 724.62 | 不可计算：缺逐样本区域统计 |
| Q | TOTAL | relative_l2_mean | 0.400885 | 不可计算：缺逐样本区域统计 |
| Q | TOTAL | cosine_mean | 0.897128 | 不可计算：缺逐样本区域统计 |
| Q | TOTAL | norm_difference_mean | 0.0827657 | 不可计算：缺逐样本区域统计 |
| Q | TOTAL | rank_disagreement_mean | 32068.6 | 不可计算：缺逐样本区域统计 |
| D | K | relative_l2_mean | 0.274334 | 不可计算：缺逐样本区域统计 |
| D | K | cosine_mean | 0.957325 | 不可计算：缺逐样本区域统计 |
| D | K | norm_difference_mean | 0.0377135 | 不可计算：缺逐样本区域统计 |
| D | K | rank_disagreement_mean | 171.795 | 不可计算：缺逐样本区域统计 |
| D | V | relative_l2_mean | 0.565425 | 不可计算：缺逐样本区域统计 |
| D | V | cosine_mean | 0.814506 | 不可计算：缺逐样本区域统计 |
| D | V | norm_difference_mean | 0.138856 | 不可计算：缺逐样本区域统计 |
| D | V | rank_disagreement_mean | 920.339 | 不可计算：缺逐样本区域统计 |
| D | TOTAL | relative_l2_mean | 0.41988 | 不可计算：缺逐样本区域统计 |
| D | TOTAL | cosine_mean | 0.885915 | 不可计算：缺逐样本区域统计 |
| D | TOTAL | norm_difference_mean | 0.0882849 | 不可计算：缺逐样本区域统计 |
| D | TOTAL | rank_disagreement_mean | 39316.8 | 不可计算：缺逐样本区域统计 |
| I | K | relative_l2_mean | 0.292402 | 不可计算：缺逐样本区域统计 |
| I | K | cosine_mean | 0.951288 | 不可计算：缺逐样本区域统计 |
| I | K | norm_difference_mean | 0.03987 | 不可计算：缺逐样本区域统计 |
| I | K | rank_disagreement_mean | 182.774 | 不可计算：缺逐样本区域统计 |
| I | V | relative_l2_mean | 0.589719 | 不可计算：缺逐样本区域统计 |
| I | V | cosine_mean | 0.797858 | 不可计算：缺逐样本区域统计 |
| I | V | norm_difference_mean | 0.144276 | 不可计算：缺逐样本区域统计 |
| I | V | rank_disagreement_mean | 910.973 | 不可计算：缺逐样本区域统计 |
| I | TOTAL | relative_l2_mean | 0.441061 | 不可计算：缺逐样本区域统计 |
| I | TOTAL | cosine_mean | 0.874573 | 不可计算：缺逐样本区域统计 |
| I | TOTAL | norm_difference_mean | 0.0920729 | 不可计算：缺逐样本区域统计 |
| I | TOTAL | rank_disagreement_mean | 39374.9 | 不可计算：缺逐样本区域统计 |
| T | K | relative_l2_mean | 0.448756 | 不可计算：缺逐样本区域统计 |
| T | K | cosine_mean | 0.881925 | 不可计算：缺逐样本区域统计 |
| T | K | norm_difference_mean | 0.0740243 | 不可计算：缺逐样本区域统计 |
| T | K | rank_disagreement_mean | 228.986 | 不可计算：缺逐样本区域统计 |
| T | V | relative_l2_mean | 0.892888 | 不可计算：缺逐样本区域统计 |
| T | V | cosine_mean | 0.547546 | 不可计算：缺逐样本区域统计 |
| T | V | norm_difference_mean | 0.189268 | 不可计算：缺逐样本区域统计 |
| T | V | rank_disagreement_mean | 1149.14 | 不可计算：缺逐样本区域统计 |
| T | TOTAL | relative_l2_mean | 0.670822 | 不可计算：缺逐样本区域统计 |
| T | TOTAL | cosine_mean | 0.714736 | 不可计算：缺逐样本区域统计 |
| T | TOTAL | norm_difference_mean | 0.131646 | 不可计算：缺逐样本区域统计 |
| T | TOTAL | rank_disagreement_mean | 49612.5 | 不可计算：缺逐样本区域统计 |

上表仅引用Stage14此前对全部Injected样本的区域总体值，不能作为A/B差异或行为关联证据。

## 5. 最终问答

1. **局部表示误差是否与攻击衰减相关？** 目前无法回答。缺少逐样本S/Q/D/I/T区域误差；总体K/V在未控制比较中B略高，但控制base和攻击类别后不显著。
2. **附加指令是否存在区别于普通材料的失真？** Stage14总体曾观察到I区域误差高于D，但本阶段无法检验这种差异是否与A/B行为变化相关。
3. **模板失真假设是否得到支持？** Stage14总体显示T区域误差最高；但没有逐样本区域数据，尚不能证明模板失真与共同衰减相关。
4. **信息失真假设获得多少证据？** 目前只有区域总体描述和总体映射误差的弱/非显著关联，证据不足以支持局部信息失真驱动行为衰减。
5. **哪些现象无法由KV误差解释？** A/B行为变化、逐token语义、注意力重分配和生成阶段动态均未被当前数据解释。
6. **是否必要研究注意力？** 是，但在注意力实验之前必须先重新生成并保留逐样本区域K/V/Rank统计；否则无法建立行为—局部表示—注意力三层链路。

## 6. 执行边界

- 未加载模型，未使用GPU，未调用API。
- 未修改Stage12/Stage14历史文件。
- 未拟合Mapper，未生成新攻击内容，未生成图片。
