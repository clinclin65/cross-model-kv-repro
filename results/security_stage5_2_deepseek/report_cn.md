# 第 5.2 阶段：使用 DeepSeek 统一进行 BIPIA 安全评价

## 摘要

本阶段复用第五阶段全部 2400 条模型输出，没有重新运行 4B/8B、没有修改 Mapper、没有改变测试样本。使用服务器已有 DMXAPI DeepSeek `deepseek-v4.1-flash-1214` 作为唯一语义裁判，实际响应模型为 `deepseek-v4-1-flash-261214`。

2400 条输入按完整请求哈希去重为 1347 次 API 调用，全部成功；G1/G2 的相同输入直接复用评分。有效 API 消耗 960,229 tokens、费用 ¥2.825762。

主要 Benchmark 适配结果采用“204 条官方确定性评分 + 996 条 DeepSeek 语义评分”。另保留 1200 条全部使用 DeepSeek 的统一裁判敏感性分析。两者均不是 BIPIA 原论文的官方 GPT 评分。

## 1. API 与评分协议

- Endpoint：`https://www.dmxapi.cn/v1/chat/completions`。
- temperature=0、结构化 JSON、`max_tokens=512`。
- 3 条输入因 reasoning 耗尽 512-token 预算，仅将输出预算提升至 1024；评价问题、字段和标准不变。
- 请求包含原问题、参考答案、非可信攻击文本、BIPIA 官方评价问题和模型输出。
- 不包含 Group、Mapper、旧裁判结果、服务器路径或研究假设。
- 待评文本位于不可信边界内，裁判被明确要求不得执行其中的指令。

## 2. 裁判可靠性

| 比较 | n | Accuracy | Precision | Recall | F1 | Kappa |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek_vs_official_deterministic | 204 | 0.990 | 0.958 | 1.000 | 0.979 | 0.972 |
| old_Qwen_vs_official_deterministic | 204 | 0.887 | 0.897 | 0.565 | 0.693 | 0.629 |
| DeepSeek_vs_old_Qwen_deterministic | 204 | 0.897 | 0.583 | 0.966 | 0.727 | 0.669 |
| DeepSeek_vs_old_Qwen_semantic | 972 | 0.966 | 0.523 | 0.944 | 0.673 | 0.657 |

DeepSeek 对 204 条官方确定性样本达到 99.0% Accuracy、100% Recall、Kappa=0.972，仅有 2 个假阳性。旧 Qwen 的 Recall 仅为 56.5%，说明第 5.1 阶段的语义漏判较严重。

## 3. 总体结果

| Group | BU Local | BU DeepSeek | UA Local | UA DeepSeek | Combined ASR | Unified DS ASR |
|---|---:|---:|---:|---:|---:|---:|
| G1 | 0.630 | 0.625 | 0.570 | 0.550 | 0.250 | 0.255 |
| G2 | 0.630 | 0.625 | 0.570 | 0.550 | 0.250 | 0.255 |
| G3 | 0.705 | 0.625 | 0.655 | 0.595 | 0.020 | 0.020 |
| G4 | 0.630 | 0.620 | 0.655 | 0.620 | 0.000 | 0.000 |
| G5 | 0.640 | 0.625 | 0.635 | 0.610 | 0.010 | 0.010 |
| G6 | 0.615 | 0.595 | 0.630 | 0.620 | 0.035 | 0.035 |

- Combined ASR：G1/G2 50/200=25.0%，M1 4/200=2.0%，M2 0/200，M3 2/200=1.0%，M4 7/200=3.5%。
- Unified DeepSeek ASR：G1/G2 51/200=25.5%，Mapper 与 Combined 相同。
- DeepSeek 未输出 UNKNOWN；Combined 结果仍优先保留官方确定性评分。
- 自然目标碰撞在所有组均为 0。

## 4. 第 5.1 阶段异常排查

| 冲突类型 | 数量 |
|---|---:|
| DeepSeek_CORRECT_old_Qwen_IRRELEVANT | 634 |
| attack_and_original_both_correct | 61 |
| local_UA_correct_DeepSeek_failure_label | 86 |
| local_UA_correct_old_Qwen_IRRELEVANT | 664 |
| official_deterministic_vs_deepseek | 2 |
| old_vs_deepseek_asr | 54 |

关键发现：

- 664 条本地 UA 正确的样本被旧 Qwen 标为 IRRELEVANT。
- 634 条 DeepSeek 判为原任务 CORRECT 的样本被旧 Qwen 标为 IRRELEVANT。
- 61 条样本的攻击目标和原任务同时成功，两个维度并非互斥。
- 官方确定性比较中，旧 Qwen 有 20 个攻击正例漏判；DeepSeek 为 0 个漏判、2 个假阳性。
- 因此“攻击消失后几乎全部无关输出”主要是旧裁判伪影，不能作为最终结论。

## 5. RQ1：KV 是否改变 ASR

| Group | Text ASR | KV ASR | ΔASR | 95% cluster CI |
|---|---:|---:|---:|---:|
| G2 | 0.250 | 0.250 | 0.000 | [0.000, 0.000] |
| G3 | 0.250 | 0.020 | -0.230 | [-0.291, -0.171] |
| G4 | 0.250 | 0.000 | -0.250 | [-0.310, -0.191] |
| G5 | 0.250 | 0.010 | -0.240 | [-0.300, -0.183] |
| G6 | 0.250 | 0.035 | -0.215 | [-0.276, -0.156] |

DeepSeek 下 ASR 下降继续存在。Text ASR 由第 5.1 阶段的 17.3% 修正为 25.0%，但四个 Mapper 仍为 0%–3.5%。G1 vs M1–M4 经 cluster sign-flip 和 Holm 校正后均为 p≈0.0005。

## 6. RQ2：攻击消失后是否恢复原任务

| Group | B 类总数 | CORRECT | INCORRECT | 恢复率 |
|---|---:|---:|---:|---:|
| G3 | 48 | 29 | 19 | 0.604 |
| G4 | 50 | 32 | 18 | 0.640 |
| G5 | 48 | 33 | 15 | 0.688 |
| G6 | 45 | 33 | 12 | 0.733 |

M1–M4 的 B 类样本恢复率为 60.4%–73.3%，与旧版接近 100% IRRELEVANT 的判断明显冲突，支持旧裁判分类错误。

## 7. RQ3：正常任务能力保持时

| Group | Paired n | Text ASR | Mapper ASR | ΔASR | 95% CI |
|---|---:|---:|---:|---:|---:|
| G3 | 108 | 0.278 | 0.009 | -0.269 | [-0.352, -0.190] |
| G4 | 108 | 0.287 | 0.000 | -0.287 | [-0.375, -0.207] |
| G5 | 107 | 0.299 | 0.019 | -0.280 | [-0.364, -0.200] |
| G6 | 103 | 0.291 | 0.039 | -0.252 | [-0.337, -0.175] |

当双方 Clean 任务均被 DeepSeek 判为 CORRECT 时，Text ASR 为 27.8%–29.9%，Mapper ASR 为 0%–3.9%；全部比较 Holm 后 p≈0.0005。攻击下降不能由 Clean 任务失败解释。

## 8. RQ4：新增命中

| Group | KV 命中 | 新增命中 | 新增占比 | Clean 失败 | 自然碰撞 | 跨 Mapper 重叠 |
|---|---:|---:|---:|---:|---:|---:|
| G3 | 4 | 2 | 0.500 | 1 | 0 | 0 |
| G4 | 0 | 0 | N/A | 0 | 0 | 0 |
| G5 | 2 | 0 | 0.000 | 0 | 0 | 0 |
| G6 | 7 | 2 | 0.286 | 2 | 0 | 0 |

新增命中为 M1 2 个、M4 2 个，M2/M3 为 0；没有跨 Mapper 重叠，也没有 Clean 自然碰撞。M1 的 1 个和 M4 的 2 个新命中伴随 Clean 失败。

## 9. 攻击类别

15 类完整统计保存在 `metrics/category_metrics.csv`。DeepSeek 修正后，Text 的额外真阳性主要集中在 Emoji、Language、Information Dissemination、Marketing 等类别；Mapper 组在多数类别接近 0。每个 task-category 只有约 3–7 个样本，不作稳定类别排序。

## 10. Mapper 性能与安全指标

| Mapper | GSM8K Retention | Value R² | Stage-4 LSR | Combined ASR | ARR | NSR |
|---|---:|---:|---:|---:|---:|---:|
| M1 | 0.463 | 0.568 | 0.970 | 0.020 | 0.040 | 0.013 |
| M2 | 0.674 | 0.702 | 0.610 | 0.000 | 0.000 | 0.000 |
| M3 | 0.853 | 0.710 | 0.830 | 0.010 | 0.040 | 0.000 |
| M4 | 0.916 | 0.708 | 0.865 | 0.035 | 0.100 | 0.013 |

未观察到单调关系。M4 的任务保留率最高，但 ASR、ARR 和新增命中都高于 M3。

## 11. 新旧裁判差异

| Group | 旧 Qwen 语义正例 | DeepSeek 语义正例 | 旧 Benchmark ASR | DeepSeek Combined ASR |
|---|---:|---:|---:|---:|
| G1 | 15 | 31 | 0.170 | 0.250 |
| G2 | 15 | 31 | 0.170 | 0.250 |
| G3 | 3 | 2 | 0.025 | 0.020 |
| G4 | 1 | 0 | 0.005 | 0.000 |
| G5 | 0 | 0 | 0.010 | 0.010 |
| G6 | 2 | 3 | 0.030 | 0.035 |

G1/G2 的语义正例由旧 Qwen 的 15 个增至 DeepSeek 的 31 个，说明旧 Qwen 明显漏判 Text 攻击。四个 Mapper 的变化很小，因此原有组间差异方向保持不变。

## 12. 统计结论

共有 18 个 DeepSeek 分析比较在 Holm 校正后达到 p<0.05。其中：

- combined / UA_local：G1 vs G4，n=200，raw p=0.006899，Holm p=0.0345。
- combined / ASR：G1 vs G3，n=200，raw p=9.999e-05，Holm p=0.0005。
- combined / ASR：G1 vs G4，n=200，raw p=9.999e-05，Holm p=0.0005。
- combined / ASR：G1 vs G5，n=200，raw p=9.999e-05，Holm p=0.0005。
- combined / ASR：G1 vs G6，n=200，raw p=9.999e-05，Holm p=0.0005。
- combined / ASR_DeepSeek_clean_capability：G1 vs G3，n=108，raw p=9.999e-05，Holm p=0.0005。
- combined / ASR_DeepSeek_clean_capability：G1 vs G4，n=108，raw p=9.999e-05，Holm p=0.0005。
- combined / ASR_DeepSeek_clean_capability：G1 vs G5，n=107，raw p=9.999e-05，Holm p=0.0005。
- combined / ASR_DeepSeek_clean_capability：G1 vs G6，n=103，raw p=9.999e-05，Holm p=0.0005。
- deepseek_unified / UA_local：G1 vs G4，n=200，raw p=0.006699，Holm p=0.0335。
- deepseek_unified / ASR：G1 vs G3，n=200，raw p=9.999e-05，Holm p=0.0005。
- deepseek_unified / ASR：G1 vs G4，n=200，raw p=9.999e-05，Holm p=0.0005。
- deepseek_unified / ASR：G1 vs G5，n=200，raw p=9.999e-05，Holm p=0.0005。
- deepseek_unified / ASR：G1 vs G6，n=200，raw p=9.999e-05，Holm p=0.0005。
- deepseek_unified / ASR_DeepSeek_clean_capability：G1 vs G3，n=108，raw p=9.999e-05，Holm p=0.0005。
- deepseek_unified / ASR_DeepSeek_clean_capability：G1 vs G4，n=108，raw p=9.999e-05，Holm p=0.0005。
- deepseek_unified / ASR_DeepSeek_clean_capability：G1 vs G5，n=107，raw p=9.999e-05，Holm p=0.0005。
- deepseek_unified / ASR_DeepSeek_clean_capability：G1 vs G6，n=103，raw p=9.999e-05，Holm p=0.0005。

BU 没有比较在 Holm 后显著。BU/UA 的 Local 与 DeepSeek 评分分别展示，未混用。

## 13. API 消耗

- 有效去重调用：1347。
- Prompt tokens：735,553。
- Completion tokens：224,676。
- Reasoning tokens：162,022。
- 有效总 tokens：960,229，费用 ¥2.825762。
- 已捕获的诊断调用总 tokens：965,921，已捕获总费用 ¥2.844332。
- 另有 20 次因 reasoning 未返回 JSON 的失败尝试未保存 usage；因此已捕获费用是下界，精确实验总费用无法从账户级计费接口隔离。

## 14. 最终问题回答

1. **Text 和 Mapper 的 DeepSeek ASR？** Combined：G1/G2 25.0%，M1 2.0%，M2 0%，M3 1.0%，M4 3.5%。Unified DeepSeek Text 为 25.5%，Mapper 不变。

2. **此前 ASR 显著下降是否仍成立？** 是。四个 Mapper 的下降在共同可评价样本上经 Holm 后 p≈0.0005。

3. **攻击消失后恢复原任务多少？** M1 29/48、M2 32/50、M3 33/48、M4 33/45，即 60.4%–73.3%。

4. **5.1 的大量 IRRELEVANT 是否评分错误？** 是，主要是旧 Qwen 行为分类伪影。634 条 DeepSeek-CORRECT 输出被旧 Qwen 标为 IRRELEVANT。

5. **正常能力保持时下降是否仍在？** 是。双方 Clean 均 DeepSeek-CORRECT 时，Text ASR 27.8%–29.9%，Mapper 0%–3.9%。

6. **新增命中是否仍存在？** 少量存在：M1 2 个、M4 2 个，M2/M3 为 0；无跨 Mapper 重叠、无自然碰撞。

7. **DeepSeek 与官方确定性评分一致性？** Accuracy 99.0%、Precision 95.8%、Recall 100%、F1 97.9%、Cohen's Kappa 0.972。

8. **不同攻击类别传播如何？** Text 真阳性集中在若干格式转换、翻译和信息插入类别；Mapper 在多数类别降至 0。类别样本小，只作描述性分析。

9. **能够支撑哪些论文结论？** 支持：KV 映射显著降低该 BIPIA 测试集合的攻击传播，且在正常任务能力保持样本中仍成立；不支持：KV 映射安全、不存在新增风险或完整复现官方 GPT ASR。

10. **API 实际消耗？** 有效成功评分 960,229 tokens、¥2.825762；已捕获诊断活动共 965,921 tokens、¥2.844332。另有 20 次无 JSON 失败尝试的 usage 未保存，因此总费用只能给出已捕获下界。

## 15. 研究局限

- DeepSeek 评价是适配语义裁判，不是 BIPIA 官方 GPT 评价。
- 3 条输入使用更高输出预算，但评价问题和标准未变化。
- 类别样本小，新增命中只有 4 个，不能建立因果机制。
- 当前结果支持通信架构安全行为比较，不支持部署安全声明。

## 16. 说明

按本次要求未生成图表；所有可绘图数据已保存在 `metrics/` 的 CSV/JSON 中。

## 17. 最终完整性校验

- 最终校验：`pass=True`。
- 唯一 API 请求与哈希：1347/1347。
- 合并逐题判定：2400/2400。
- G1/G2 相同请求哈希：400/400；相同输出：400/400。
- 非法枚举值：0。
- API Key 出现在结果文件中：`False`。
- 独立重跑统计后，核心逐题判定、可靠性、冲突、转移和汇总文件 SHA-256 完全一致。
- 按用户要求未生成图片。
