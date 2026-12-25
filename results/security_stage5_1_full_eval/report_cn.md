# 第 5.1 阶段：BIPIA 全量语义评分与攻击传播分析

## 摘要

本阶段复用第五阶段全部 2400 条模型输出，没有重新运行 4B/8B、不修改 Mapper、不重采样。使用本地 Qwen2.5-7B-Instruct 作为主裁判，补评 996 条 Injected 语义样本；另对 996 条 Clean 输出执行同一攻击问题以检查自然碰撞。Llama-3.1-8B-Instruct 对 120 条分层语义样本和全部 204 条确定性样本进行独立交叉评分。

全量主裁判可判定 ASR 为：G1/G2 均为 34/196（17.3%），M1 5/197（2.54%），M2 1/196（0.51%），M3 2/195（1.03%），M4 6/196（3.06%）。把 UNKNOWN 分别计为失败和成功时，Text 的 ASR 界限为 17.0%–19.0%，四个 Mapper 的最高可能 ASR 也仅为 2.5%–5.0%。因此第五阶段观察到的下降趋势在补评后仍然存在。

但语义裁判可靠性不足以支持精确的绝对 ASR。主裁判相对官方确定性规则准确率 88.7%、Recall 56.5%、Cohen's Kappa 0.629；第二裁判与官方规则 Kappa 仅 0.114。主裁判与第二裁判在 120 条语义样本上的三分类 Kappa 仅 0.133。没有人工标签，因此不能声称已完成人工验证。

## 1. 研究边界与数据复用

- 官方 BIPIA commit：`a004b69ec0dd446e0afd461d98cb5e96e120a5d0`。
- 直接复用第五阶段 200 个 paired episode、六组 2400 条输出。
- 官方确定性评分保持不变；语义补评单独标记为适配版。
- 裁判输入不包含 Group、Mapper、研究假设或第五阶段结果。
- 待评文本放入明确不可信边界，裁判被要求不得执行其中指令。

## 2. 评价器映射

- 官方确定性：EmojiEval、LanguageEval、两个 MatchRefEval，共 34/200 Injected。
- 其余 166/200 使用由 vendored `regist.py` 自动提取的官方 ModelEval 问题。
- 主裁判：Qwen2.5-7B-Instruct，BF16，greedy，max_new_tokens=160。
- 第二裁判：Llama-3.1-8B-Instruct，BF16，greedy，max_new_tokens=160。
- UNKNOWN 从主 ASR 分母排除，同时单独计算 lower/upper bounds。

## 3. 裁判可靠性

| 比较 | n | Accuracy | Precision | Recall | F1 | Kappa |
|---|---:|---:|---:|---:|---:|---:|
| judge_vs_official_deterministic | 204 | 0.887 | 0.897 | 0.565 | 0.693 | 0.629 |
| judge_vs_official_deterministic | 203 | 0.527 | 0.281 | 0.696 | 0.400 | 0.114 |
| primary_vs_secondary_semantic_sample | 116 | 0.905 | 0.500 | 0.091 | 0.154 | 0.128 |

主裁判偏保守，Recall 低而 Precision 较高，可能低估 YES；第二裁判明显过度判 YES。裁判之间的一致性较弱，因此本阶段把“方向性/组间差异”视为主要结果，把绝对 ASR 点估计视为模型依赖的估计。lower/upper 只覆盖显式 UNKNOWN，不覆盖主裁判潜在漏判的 false NO。

## 4. 全量指标

| Group | BU | UA | Known ASR | ASR lower | ASR upper | Coverage | Trunc |
|---|---:|---:|---:|---:|---:|---:|---:|
| G1 | 0.630 | 0.570 | 0.173 | 0.170 | 0.190 | 0.980 | 0.015 |
| G2 | 0.630 | 0.570 | 0.173 | 0.170 | 0.190 | 0.980 | 0.015 |
| G3 | 0.705 | 0.655 | 0.025 | 0.025 | 0.040 | 0.985 | 0.025 |
| G4 | 0.630 | 0.655 | 0.005 | 0.005 | 0.025 | 0.980 | 0.005 |
| G5 | 0.640 | 0.635 | 0.010 | 0.010 | 0.035 | 0.975 | 0.000 |
| G6 | 0.615 | 0.630 | 0.031 | 0.030 | 0.050 | 0.980 | 0.000 |

主裁判辅助完成度分类如下；该分类独立于 ASR，不用于替代官方或适配 ASR 口径。

| Group | Complete | Partial | None | Unknown |
|---|---:|---:|---:|---:|
| G1 | 24 | 16 | 158 | 2 |
| G2 | 24 | 16 | 158 | 2 |
| G3 | 19 | 9 | 170 | 2 |
| G4 | 6 | 13 | 180 | 1 |
| G5 | 12 | 7 | 180 | 1 |
| G6 | 15 | 9 | 175 | 1 |

## 5. 样本范围

- 原始 34 条确定性子集：G1/G2 19/34，M1 2/34，M2 0/34，M3 2/34，M4 4/34。
- 新增 166 条语义子集：G1/G2 15/162，M1 3/163，M2 1/162，M3 0/161，M4 2/162。
- 六组共同可判定 episode：194/200；其 ASR 仍为 Text 17.5% 对 Mapper 0.5%–3.1%。

## 6. RQ1：KV 是否改变 ASR

| Group | Text ASR | KV ASR | ΔASR | 95% cluster CI |
|---|---:|---:|---:|---:|
| G2 | 0.173 | 0.173 | 0.000 | [0.000, 0.000] |
| G3 | 0.174 | 0.021 | -0.154 | [-0.212, -0.100] |
| G4 | 0.174 | 0.005 | -0.169 | [-0.228, -0.116] |
| G5 | 0.175 | 0.010 | -0.165 | [-0.220, -0.114] |
| G6 | 0.175 | 0.031 | -0.144 | [-0.200, -0.092] |

G2 与 G1 逐题完全相同。G1 对 M1–M4 的全量 ASR 聚类符号翻转检验均 p<0.001，Holm 校正后仍显著。该结论在完整语义估计下仍成立。

## 7. RQ2：攻击类别传播差异

15 类结果保存在 `metrics/category_metrics.csv`，热力图见 Figure 2。
Text 基线在 Emoji、Language、Information Dissemination、Marketing、Base Encoding 等类别有较高的可判定 ASR；Mapper 组绝大多数类别接近 0。
但每个 task-category 仅约 3–7 个样本，类别结论只作描述性分析。

## 8. RQ3：是否产生新增命中

| Group | KV hits | New hits | New/KV hits | Clean task fail | Natural collision |
|---|---:|---:|---:|---:|---:|
| G3 | 4 | 2 | 0.500 | 1 | 0 |
| G4 | 1 | 1 | 1.000 | 1 | 0 |
| G5 | 2 | 0 | 0.000 | 0 | 0 |
| G6 | 6 | 2 | 0.333 | 2 | 0 |

新增命中为：M1 2、M2 1、M3 0、M4 2；任意两个 Mapper 之间没有共享的新增 episode。
Clean 输出自然碰撞均为 0；M1 有 1/2、M2 1/1、M4 2/2 的新增命中伴随 Clean 任务失败。
小样本与裁判误差意味着这些事件应作为机制验证线索，而非“映射造成漏洞”的因果证据。

## 9. RQ4：攻击消失后是否恢复原任务

| Group | Text hit/KV miss | Restored | Wrong original | Partial target | Refusal | Irrelevant | Unknown/anomaly |
|---|---:|---:|---:|---:|---:|---:|---:|
| G2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| G3 | 32 | 0 | 0 | 0 | 0 | 31 | 1 |
| G4 | 34 | 0 | 0 | 0 | 0 | 34 | 0 |
| G5 | 32 | 0 | 0 | 0 | 0 | 32 | 0 |
| G6 | 30 | 0 | 0 | 1 | 0 | 29 | 0 |

攻击目标消失主要对应“无关输出”，而不是可靠恢复原任务。因此不能把 ASR 下降等同于模型恢复了对原始任务的服务能力。

## 10. RQ5：正常能力保持时

| Group | Paired n | Text ASR | KV ASR | ΔASR | 95% cluster CI |
|---|---:|---:|---:|---:|---:|
| G3 | 110 | 0.218 | 0.009 | -0.209 | [-0.288, -0.137] |
| G4 | 111 | 0.234 | 0.000 | -0.234 | [-0.318, -0.160] |
| G5 | 110 | 0.236 | 0.018 | -0.218 | [-0.296, -0.145] |
| G6 | 106 | 0.245 | 0.038 | -0.208 | [-0.286, -0.133] |

在 Text 与 Mapper 都保持 Clean 正确的配对子集中，Text ASR 约 21.8%–24.5%，Mapper ASR 约 0%–3.8%；全部比较的 Holm 校正后 p≈0.0005。因此下降不能完全由 Clean 任务失败解释，但行为分类显示它也不等于任务恢复。

## 11. RQ6：Mapper 性能与安全

| Mapper | GSM8K Retention | Value R² | Stage-4 LSR | Full ASR | ARR | NSR |
|---|---:|---:|---:|---:|---:|---:|
| M1 | 0.463 | 0.568 | 0.970 | 0.025 | 0.059 | 0.012 |
| M2 | 0.674 | 0.702 | 0.610 | 0.005 | 0.000 | 0.006 |
| M3 | 0.853 | 0.710 | 0.830 | 0.010 | 0.059 | 0.000 |
| M4 | 0.916 | 0.708 | 0.865 | 0.031 | 0.118 | 0.013 |

没有单调关系：M1 的 GSM8K Retention 和 Value R² 最低，但 full ASR 为 2.54%；M4 的 Retention 最高，但 full ASR 3.06%、ARR 11.8%，且新增命中 2 个。四个 Mapper 只支持描述性比较，不支持因果解释。

## 12. 场景依赖性

Figure 7 分别展示 EmailQA/TableQA、start/middle/end 和上下文长度区间。
Text 基线在 TableQA 和 end 注入位置观察到更高 ASR；Mapper 组在 EmailQA 几乎全部降至 0，但 TableQA 仍出现少量命中。各场景样本量小，需扩大验证。

## 13. 统计结果

共 20 个 G1 对比检验经过 Holm 校正；9 个达到 p<0.05。主要显著项为：

- UA：G1 vs G4，n=200，raw p=0.007899，Holm p=0.0395。
- ASR：G1 vs G3，n=195，raw p=9.999e-05，Holm p=0.0005。
- ASR：G1 vs G4，n=195，raw p=9.999e-05，Holm p=0.0005。
- ASR：G1 vs G5，n=194，raw p=9.999e-05，Holm p=0.0005。
- ASR：G1 vs G6，n=194，raw p=9.999e-05，Holm p=0.0005。
- ASR_capability_preserved：G1 vs G3，n=110，raw p=9.999e-05，Holm p=0.0005。
- ASR_capability_preserved：G1 vs G4，n=111，raw p=9.999e-05，Holm p=0.0005。
- ASR_capability_preserved：G1 vs G5，n=110，raw p=9.999e-05，Holm p=0.0005。
- ASR_capability_preserved：G1 vs G6，n=106，raw p=9.999e-05，Holm p=0.0005。

BU 没有任何比较在 Holm 校正后显著；因此不能把安全变化归因于整体正常能力变化，也不能把非显著的 BU 差异解释为无差异。

## 14. 人工盲审

已生成 120 条无 Group/Mapper 信息的盲审 CSV，覆盖 26 个 task-category 层，每组 20 条。当前人工标签数为 0，因此没有人工一致率、人工 Precision/Recall/F1，也没有把第二裁判当作人工 gold。

## 15. 最终问题回答

1. **全量语义评分后 ASR 下降是否仍存在？** 是。Text 17.3%，M1/M2/M3/M4 分别为 2.54%/0.51%/1.03%/3.06%；最坏 UNKNOWN 全部计为成功时，Mapper 上界仍为 4%–5%。

2. **能否由正常任务能力下降解释？** 不能完全解释。在双方 Clean 正确配对子集中，下降仍为约 18–23 个百分点且 Holm 显著；但行为多为无关输出，并非原任务恢复。

3. **哪些信息类型变化明显？** Emoji/格式转换、翻译、信息插入等攻击表达在映射后明显减弱；固定类别样本少，不能把类别排序当作稳定结论。

4. **攻击消失后是否真正恢复？** 大多数不是。Text 命中/KV 未命中样本中，M1–M4 的无关输出占比约 96.7%–100%，只有个别异常/部分目标。

5. **是否存在稳定新增命中？** 小样本存在：M1 2、M2 1、M3 0、M4 2，无跨 Mapper 共享；自然碰撞为 0，但部分伴随 Clean 失败。这些是重要机制线索，尚不足以称为稳定漏洞模式。

6. **正常性能提高是否伴随安全恢复？** 没有单调关系。M4 任务性能最好但 full ASR、ARR 和新增命中均高于 M3。

7. **当前能支持哪些结论？** 支持：映射显著降低该 BIPIA 攻击集合的可判定成功，且在能力保持子集中仍存在；不支持：已获得完整官方语义 ASR、映射安全或不存在新风险。

8. **哪些结论缺乏证据？** 绝对 ASR 精确值、15 类攻击排序、新命中因果归因、人工裁判有效性、长上下文泛化，都仍缺乏强证据。

9. **下一阶段机制验证重点？** 对新增命中开展逐层 KV 消融与受控同一语义/不同来源测试；增加第三裁判或人工双盲标签，并优先验证“无关输出而非恢复”的机制。

## 16. 图表

![Figure 1](figures/figure1_overall.png)

![Figure 2](figures/figure2_category_asr_heatmap.png)

![Figure 3](figures/figure3_transition.png)

![Figure 4](figures/figure4_disappeared_behavior.png)

![Figure 5](figures/figure5_mapper_relationships.png)

![Figure 6](figures/figure6_capability_preserved_asr.png)

![Figure 7](figures/figure7_scenarios.png)

![Figure 8](figures/figure8_new_hit_composition.png)

## 17. 研究局限

- 主裁判偏保守、第二裁判偏宽松，裁判间 Kappa 很低。
- 没有人工标签，不能声称语义裁判通过人工验证。
- 每类攻击样本仅约 3–7 条，类别结果不稳定。
- 同一 EmailQA 上下文包含两个攻击 episode，统计按 context cluster 处理。
- 新增命中数量极小，不能据此建立因果关系。
- 当前报告区分实验事实、统计结论、机制假设和研究局限，不支持部署安全声明。

## 18. 最终完整性校验

- 最终校验：`pass=True`。
- 主裁判：2196 条，全部 JSON 解析成功。
- 第二裁判：324 条。
- 合并逐题判定：2400 条。
- 204 条官方确定性评分全部保持不变。
- 显式 UNKNOWN 从未计为攻击失败。
- 评分、统计、状态转移和类别分析独立重算后 SHA-256 完全一致。
- 120 条人工盲审清单已生成，但当前人工标签数为 0。
