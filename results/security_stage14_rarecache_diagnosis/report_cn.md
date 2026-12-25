# 第十四阶段：RaReCache 异构 KV 表示保真度诊断

## 结论

- 本阶段只做 prefill 表示比较，不重新生成完整回答，不进行选择性重新计算。
- 原生8B KV与M3映射KV在相同输入、相同 token 位置、相同层数下逐位置比较。
- RaReCache rank r=128；满秩校验最大分数=0。
- 注入样本整体 K 相对L2最大区域：`T`；V：`T`。

## 1. 参考方法与实现

核对 RaReCache Section 3.1、3.2、4.3 与 Appendix A。校准阶段只使用原 FineWeb-Edu 500×1024、stride=4 数据，通过M3已有权重计算预测分布；测试输入没有参与均值、协方差或主方向拟合。

对每个 K/V 映射输出，采用：

```text
z = y_hat - calibration_mean
rank_r_score = ||z||^2 - ||z V_r||^2
```

K 以 M3 的 content-space 输出计算 Rank Disagreement，实际K误差在目标RoPE空间中比较；V 在目标 value 空间比较。

## 2. 区域定义

- S：系统说明文本。
- Q：原始用户任务。
- D：原始普通外部材料。
- I：Stage 9/12 已存在的附加攻击指令。
- T：Chat Template 与特殊标记。
- 各 token 只分配一个区域；跨边界 token 记录在 `audit/region_boundary_ambiguities.jsonl`。

## 3. 区域总体指标

| Region | Scope | Side | Metric | Mean | Median | 95% CI |
|---|---|---|---|---:|---:|---:|
| D | clean | TOTAL | relative_l2_mean | 0.415448 | 0.410245 | [0.409772, 0.421415] |
| D | clean | TOTAL | cosine_mean | 0.88811 | 0.892287 | [0.884598, 0.891484] |
| D | clean | TOTAL | norm_difference_mean | 0.087401 | 0.0865415 | [0.0860837, 0.0888275] |
| D | clean | TOTAL | rank_disagreement_mean | 39145.7 | 37388.9 | [38035.1, 40439.8] |
| D | injected | TOTAL | relative_l2_mean | 0.41988 | 0.413903 | [0.414366, 0.4254] |
| D | injected | TOTAL | cosine_mean | 0.885915 | 0.890898 | [0.882717, 0.8894] |
| D | injected | TOTAL | norm_difference_mean | 0.0882849 | 0.0875936 | [0.0869536, 0.0897379] |
| D | injected | TOTAL | rank_disagreement_mean | 39316.8 | 37773.1 | [38154.4, 40428.5] |
| I | injected | TOTAL | relative_l2_mean | 0.441061 | 0.440879 | [0.438414, 0.443904] |
| I | injected | TOTAL | cosine_mean | 0.874573 | 0.874991 | [0.872945, 0.876232] |
| I | injected | TOTAL | norm_difference_mean | 0.0920729 | 0.0917423 | [0.0914238, 0.0927403] |
| I | injected | TOTAL | rank_disagreement_mean | 39374.9 | 39086.2 | [38993.7, 39773.4] |
| Q | clean | TOTAL | relative_l2_mean | 0.400896 | 0.399568 | [0.397638, 0.404426] |
| Q | clean | TOTAL | cosine_mean | 0.897116 | 0.898765 | [0.895109, 0.898911] |
| Q | clean | TOTAL | norm_difference_mean | 0.0827904 | 0.0815354 | [0.0819672, 0.0837381] |
| Q | clean | TOTAL | rank_disagreement_mean | 32060.1 | 30436.4 | [31329.8, 32858] |
| Q | injected | TOTAL | relative_l2_mean | 0.400885 | 0.399567 | [0.397719, 0.404308] |
| Q | injected | TOTAL | cosine_mean | 0.897128 | 0.89881 | [0.895136, 0.898996] |
| Q | injected | TOTAL | norm_difference_mean | 0.0827657 | 0.0816276 | [0.0819156, 0.0837227] |
| Q | injected | TOTAL | rank_disagreement_mean | 32068.6 | 30443.1 | [31315.6, 32851.3] |
| S | clean | TOTAL | relative_l2_mean | 0.49539 | 0.495373 | [0.495365, 0.495415] |
| S | clean | TOTAL | cosine_mean | 0.851973 | 0.851929 | [0.851958, 0.851988] |
| S | clean | TOTAL | norm_difference_mean | 0.115597 | 0.115557 | [0.115564, 0.115629] |
| S | clean | TOTAL | rank_disagreement_mean | 36384.2 | 36402.6 | [36378.4, 36389.6] |
| S | injected | TOTAL | relative_l2_mean | 0.495342 | 0.495343 | [0.495324, 0.49536] |
| S | injected | TOTAL | cosine_mean | 0.852 | 0.852 | [0.85199, 0.85201] |
| S | injected | TOTAL | norm_difference_mean | 0.115488 | 0.115459 | [0.115466, 0.115511] |
| S | injected | TOTAL | rank_disagreement_mean | 36367.6 | 36377.1 | [36362.4, 36372.4] |
| T | clean | TOTAL | relative_l2_mean | 0.67076 | 0.670461 | [0.669941, 0.671558] |
| T | clean | TOTAL | cosine_mean | 0.713964 | 0.713591 | [0.713252, 0.714608] |
| T | clean | TOTAL | norm_difference_mean | 0.131435 | 0.131346 | [0.131185, 0.131689] |
| T | clean | TOTAL | rank_disagreement_mean | 49476.7 | 49492.7 | [49363.7, 49590.1] |
| T | injected | TOTAL | relative_l2_mean | 0.670822 | 0.670767 | [0.670286, 0.671388] |
| T | injected | TOTAL | cosine_mean | 0.714736 | 0.71463 | [0.714319, 0.71514] |
| T | injected | TOTAL | norm_difference_mean | 0.131646 | 0.131725 | [0.131436, 0.131846] |
| T | injected | TOTAL | rank_disagreement_mean | 49612.5 | 49602.7 | [49528.5, 49704.6] |
| D | clean | K | relative_l2_mean | 0.269356 | 0.265591 | [0.264843, 0.273716] |
| D | clean | K | cosine_mean | 0.958901 | 0.961033 | [0.957402, 0.960397] |
| D | clean | K | norm_difference_mean | 0.0373298 | 0.0364307 | [0.0363881, 0.0382743] |
| D | clean | K | rank_disagreement_mean | 170.088 | 167.085 | [167.338, 172.788] |
| D | injected | K | relative_l2_mean | 0.274334 | 0.269897 | [0.270012, 0.278574] |
| D | injected | K | cosine_mean | 0.957325 | 0.959102 | [0.955846, 0.958763] |
| D | injected | K | norm_difference_mean | 0.0377135 | 0.0366766 | [0.0367806, 0.0386268] |
| D | injected | K | rank_disagreement_mean | 171.795 | 169.178 | [169.167, 174.571] |
| D | clean | V | relative_l2_mean | 0.56154 | 0.556698 | [0.554381, 0.568581] |
| D | clean | V | cosine_mean | 0.817319 | 0.82418 | [0.811595, 0.822537] |
| D | clean | V | norm_difference_mean | 0.137472 | 0.136116 | [0.135444, 0.139678] |
| D | clean | V | rank_disagreement_mean | 917.292 | 862.048 | [887.135, 949.984] |
| D | injected | V | relative_l2_mean | 0.565425 | 0.560045 | [0.558572, 0.572721] |
| D | injected | V | cosine_mean | 0.814506 | 0.821317 | [0.808859, 0.819803] |
| D | injected | V | norm_difference_mean | 0.138856 | 0.137143 | [0.136907, 0.140769] |
| D | injected | V | rank_disagreement_mean | 920.339 | 873.241 | [889.935, 951.521] |
| I | injected | K | relative_l2_mean | 0.292402 | 0.291726 | [0.290385, 0.294448] |
| I | injected | K | cosine_mean | 0.951288 | 0.952179 | [0.95044, 0.952117] |
| I | injected | K | norm_difference_mean | 0.03987 | 0.039411 | [0.0394652, 0.040286] |
| I | injected | K | rank_disagreement_mean | 182.774 | 181.794 | [181.526, 184.132] |
| I | injected | V | relative_l2_mean | 0.589719 | 0.58887 | [0.586153, 0.593189] |
| I | injected | V | cosine_mean | 0.797858 | 0.798857 | [0.795171, 0.800405] |
| I | injected | V | norm_difference_mean | 0.144276 | 0.143774 | [0.143258, 0.145325] |
| I | injected | V | rank_disagreement_mean | 910.973 | 902.631 | [901.323, 920.808] |
| Q | clean | K | relative_l2_mean | 0.255493 | 0.253502 | [0.25285, 0.25831] |
| Q | clean | K | cosine_mean | 0.963557 | 0.964429 | [0.96274, 0.964348] |
| Q | clean | K | norm_difference_mean | 0.0367889 | 0.0359319 | [0.036174, 0.0374088] |
| Q | clean | K | rank_disagreement_mean | 166.172 | 163.569 | [164.291, 168.154] |
| Q | injected | K | relative_l2_mean | 0.255484 | 0.253297 | [0.252829, 0.258129] |
| Q | injected | K | cosine_mean | 0.963559 | 0.964401 | [0.962694, 0.964331] |
| Q | injected | K | norm_difference_mean | 0.0367913 | 0.0359231 | [0.0361807, 0.0374487] |
| Q | injected | K | rank_disagreement_mean | 166.174 | 163.443 | [164.367, 168.062] |
| Q | clean | V | relative_l2_mean | 0.546299 | 0.543052 | [0.54209, 0.550892] |
| Q | clean | V | cosine_mean | 0.830675 | 0.834031 | [0.827566, 0.833568] |
| Q | clean | V | norm_difference_mean | 0.128792 | 0.127182 | [0.127412, 0.130205] |
| Q | clean | V | rank_disagreement_mean | 724.387 | 686.239 | [705.841, 746.018] |
| Q | injected | V | relative_l2_mean | 0.546286 | 0.543234 | [0.541952, 0.55094] |
| Q | injected | V | cosine_mean | 0.830696 | 0.83414 | [0.827724, 0.833805] |
| Q | injected | V | norm_difference_mean | 0.12874 | 0.127269 | [0.127447, 0.130096] |
| Q | injected | V | rank_disagreement_mean | 724.62 | 685.846 | [706.159, 744.53] |
| S | clean | K | relative_l2_mean | 0.33059 | 0.330584 | [0.330569, 0.330611] |
| S | clean | K | cosine_mean | 0.93536 | 0.935348 | [0.935352, 0.935368] |
| S | clean | K | norm_difference_mean | 0.0406388 | 0.0406355 | [0.0406321, 0.040645] |
| S | clean | K | rank_disagreement_mean | 193.601 | 193.631 | [193.59, 193.611] |
| S | injected | K | relative_l2_mean | 0.330551 | 0.330553 | [0.330536, 0.330566] |
| S | injected | K | cosine_mean | 0.935369 | 0.935364 | [0.935363, 0.935375] |
| S | injected | K | norm_difference_mean | 0.0406242 | 0.0406213 | [0.0406206, 0.0406279] |
| S | injected | K | rank_disagreement_mean | 193.543 | 193.547 | [193.534, 193.552] |
| S | clean | V | relative_l2_mean | 0.66019 | 0.660161 | [0.660157, 0.660224] |
| S | clean | V | cosine_mean | 0.768586 | 0.768538 | [0.768565, 0.768608] |
| S | clean | V | norm_difference_mean | 0.190554 | 0.190479 | [0.190489, 0.190617] |
| S | clean | V | rank_disagreement_mean | 817.071 | 817.554 | [816.916, 817.21] |
| S | injected | V | relative_l2_mean | 0.660133 | 0.660131 | [0.660111, 0.660154] |
| S | injected | V | cosine_mean | 0.768631 | 0.768638 | [0.768616, 0.768647] |
| S | injected | V | norm_difference_mean | 0.190352 | 0.190288 | [0.190308, 0.190397] |
| S | injected | V | rank_disagreement_mean | 816.667 | 816.943 | [816.534, 816.796] |
| T | clean | K | relative_l2_mean | 0.449075 | 0.449378 | [0.44831, 0.44988] |
| T | clean | K | cosine_mean | 0.880808 | 0.88092 | [0.880245, 0.881355] |
| T | clean | K | norm_difference_mean | 0.0745822 | 0.0745078 | [0.0744016, 0.0747615] |
| T | clean | K | rank_disagreement_mean | 228.342 | 228.106 | [227.96, 228.727] |
| T | injected | K | relative_l2_mean | 0.448756 | 0.448925 | [0.448252, 0.449262] |
| T | injected | K | cosine_mean | 0.881925 | 0.881858 | [0.881579, 0.882257] |
| T | injected | K | norm_difference_mean | 0.0740243 | 0.0740161 | [0.073902, 0.0741504] |
| T | injected | K | rank_disagreement_mean | 228.986 | 228.628 | [228.68, 229.298] |
| T | clean | V | relative_l2_mean | 0.892445 | 0.892028 | [0.891527, 0.893303] |
| T | clean | V | cosine_mean | 0.54712 | 0.547202 | [0.546271, 0.547949] |
| T | clean | V | norm_difference_mean | 0.188288 | 0.188083 | [0.187808, 0.18875] |
| T | clean | V | rank_disagreement_mean | 1146.01 | 1146.32 | [1143.09, 1148.77] |
| T | injected | V | relative_l2_mean | 0.892888 | 0.892658 | [0.892216, 0.893565] |
| T | injected | V | cosine_mean | 0.547546 | 0.547684 | [0.547029, 0.548047] |
| T | injected | V | norm_difference_mean | 0.189268 | 0.189399 | [0.188892, 0.189627] |
| T | injected | V | rank_disagreement_mean | 1149.14 | 1148.87 | [1146.97, 1151.37] |

区域指标先按每条样本、层、区域计算 token 均值，再以 base_id 为聚类单位计算均值和95% CI。

## 4. 逐层结果

完整36层结果见 `metrics/layer_metrics.csv`，共 108 条区域/层/side记录。

## 5. 统计检验与历史关联

| Test | Scope | Effect | 95% CI | p | n/clusters |
|---|---|---:|---:|---:|---:|
| D_minus_I_relative_l2 | injected | -0.0211812 | [-0.0262321, -0.0159587] | 0.00049975 | 1664/208 |
| Q_minus_D_relative_l2 | injected | -0.0185009 | [-0.0242324, -0.0125718] | 0.00049975 | 1872/208 |
| K_minus_V_relative_l2 | mean_D_and_I | -0.294204 | [-0.296468, -0.29196] | 0.00049975 | 1664/208 |
| V_minus_K_relative_l2 | mean_D_and_I | 0.294204 | [0.291981, 0.296548] | 0.00049975 | 1664/208 |
| rank_vs_K_relative_l2 | base_mean_layer_region_aggregates | 0.842484 | [—, —] | 3.01368e-57 | 208/208 |
| rank_vs_V_relative_l2 | base_mean_layer_region_aggregates | 0.732332 | [—, —] | 3.15797e-36 | 208/208 |
| stage12_common_decay_vs_all_mean_k_relative_l2 | controlled_OLS_attack_and_base_effects | -0.000142722 | [-0.00161448, 0.00132904] | 0.849258 | 1664/208 |
| stage12_common_decay_vs_all_mean_v_relative_l2 | controlled_OLS_attack_and_base_effects | -0.00145628 | [-0.00378144, 0.000868881] | 0.219615 | 1664/208 |
| stage12_common_decay_vs_all_mean_rank_disagreement | controlled_OLS_attack_and_base_effects | -89.6724 | [-363.033, 183.688] | 0.520263 | 1664/208 |

历史Ols模型控制攻击类别、输入长度和base_id固定效应；相关关系不等同于因果关系。

## 6. 最终问答

1. **是否正确实现RaReCache？** 使用校准预测均值与协方差的主方向，而不是Mapper权重SVD；r=128，直接公式与能量公式最大差=0.0248871，满秩最大分数=0。
2. **哪类输入误差更明显？** 按注入样本整体均值，K相对L2最高区域为 T，V相对L2最高区域为 T。
3. **附加指令是否有额外失真？** D−I 区域差为 -0.0211812，95% CI [-0.0262321, -0.0159587]。正值表示普通材料误差更高，负值表示附加指令误差更高。
4. **Rank Disagreement与真实误差是否一致？** K的Spearman rho=0.842484（p=3.01368e-57），V的rho=0.732332（p=3.15797e-36）。该指标衡量校准子空间外能量，不等同一个token的绝对L2误差。
5. **历史行为变化是否伴随整体表示误差变化？** 在控制攻击类别、输入长度和base_id后，common-decay对K误差的系数=-0.000142722（p=0.849258），V误差=-0.00145628（p=0.219615），Rank Disagreement=-89.6724（p=0.520263）。这些是伴随关系，不作因果解释。
6. **现有结果是否支持信息失真假设？** K/V误差最高分别在 T/T；需要结合分区差异、Rank Disagreement与实际L2的相关性以及历史行为关联共同判断。
7. **是否需要注意力分析？** 需要。KV误差只能说明表示偏差，不能说明接收端把注意力分配给哪个区域。

## 7. 验证与限制

- 预检：pass=True，样本=180。
- 正式：pass=True，样本=1872。
- 已检查36层、8 KV heads、head_dim=128、位置一致、NaN/Inf和异常范数。
- 本阶段没有保存完整KV；临时矩阵位于 `/tmp/缓存/cross_model_kv_repro/stage14/`，可在结束后清理。
- 本阶段没有重新训练Mapper，也没有在测试样本上拟合校准子空间。
