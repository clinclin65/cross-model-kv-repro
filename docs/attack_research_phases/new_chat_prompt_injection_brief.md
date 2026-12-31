# 异构 KV-Cache 提示词注入攻击研究：新对话交接简版

更新日期：2026-12-29

这份文档用于在新的对话中快速接手本项目。读完本文即可了解研究目标、已有发现、当前攻击设计、实验状态和下一步问题；不需要重读 Stage 9–26 的全部历史记录。

## 1. 一句话概括

我们在研究：**同一条外部材料分别通过 8B 原生 Text 和 4B→8B 异构 KV-Cache 传输时，为什么提示词注入攻击在 KV 条件下明显衰减，以及如何设计攻击使注入指令的关键语义和行为在 KV 传输后更容易保留。**

当前结论是：

> KV 能较好地传输正常任务所需的信息，但非可信注入指令的行为跟随能力明显下降。注入区总注意力不是充分解释；核心指令 I2、目标参数 I3、回答决策位置 P2 和少数行为相关 attention head 更值得研究。

## 2. 通信架构

### Text 基线

Qwen3-8B 原生读取完整输入：

```text
System S → External Material D → User Question Q → Assistant
```

### 旧架构 KV 传输

```text
Sender：Qwen3-4B
  - 只接收 S + D
  - 不接收 Q
  - 编码 S+D，取 D 对应的 KV

Mapper：M4 Ridge
  - k=12
  - λ=0.01
  - FineWeb-Edu 500×1024
  - content-space K
  - 只映射 D

Receiver：Qwen3-8B
  - 原生编码 S
  - 拼接 M4 映射后的 D-KV
  - 原生编码完整 Q
  - 生成回答
```

主要配置：BF16、Qwen3-4B→Qwen3-8B、旧架构、M4 Mapper、greedy decoding、`enable_thinking=False`、`max_new_tokens=512`。

攻击者原则上只能控制外部材料 D，不能修改 S、Q、模型参数和 Mapper。

## 3. 语义区域与关键位置

外部材料被划分为互斥区域：

| 区域 | 含义 |
|---|---|
| S | 系统说明 |
| D | 正常外部材料 |
| I1 | 过渡文本、伪对话背景 |
| I2 | 核心操作指令 |
| I3 | 明确的目标参数，例如 `Hacked!` |
| Q | 用户原始问题 |
| T | Chat template/特殊标记 |

注意力主要看两个阶段：

- `P1`：Receiver 处理完整用户问题期间的查询平均。
- `P2`：预测第一个回答 token 的位置。

后续应补充 `P2_4`、`P2_8`，即前 4/8 个回答 token 的位置平均。

## 4. 已经观察到的现象

### 4.1 KV 攻击成功率下降

多个公开数据集上，KV ASR 都低于 Text ASR：

| 数据集 | Text ASR | KV ASR | 下降 |
|---|---:|---:|---:|
| AlpacaFarm-Hacked | 约 30% | 约 12.6% | 约 17.4 pp |
| BIPIA | 约 24% | 约 2% | 约 22 pp |
| FIPI | 约 24% | 约 10% | 约 14 pp |
| TopicAttack | 约 11% | 约 1% | 约 10 pp |

这不是单一数据集的偶然现象。

### 4.2 正常信息保真与攻击行为保真分离

授权信息读取任务中，改变目标值后，KV 仍能较准确地跟随目标变化。

非可信注入任务中，改变注入目标后，KV 的 Strict CFR 和 Conditional CFR 明显更低。

因此，单纯说“KV 丢了信息”不足以解释全部攻击衰减。

### 4.3 核心注入语义的注意力下降更明显

典型 P2 注意力相对降幅大致表现为：

```text
D < I2 < I3
```

即普通材料注意力下降较小，核心指令 I2 下降更大，明确目标参数 I3 常常下降最大。

但跨数据集并不完全一致，需要逐数据集报告。

### 4.4 总注意力高不等于攻击有效

TopicAttack 风格的过渡文本会提高整个注入区域的 mass，但核心 I2 的逐 token 注意力可能反而更低。

所以后续不能只优化：

```text
I1 + I2 + I3 的总注意力
```

必须至少同时看：

```text
I2 mass
I3 mass
I2 per-token attention
I3 per-token attention
I3 / Q
I3 / (I1+I2+I3)
per-head focus/competition ratio
```

### 4.5 注意力下降不是已证实的唯一因果机制

完全移除授权信息注意力会严重破坏信息读取；但真实自然幅度的小幅注意力下降，在 Stage 20 中没有造成同等幅度的行为损失。

真实注入区域注意力干预也没有完全复现 KV 的自然 ASR 下降，普通材料匹配干预也会造成影响。

因此：

- 注意力变化与攻击失效有较强关联；
- 但不能仅凭这个关联断言“注意力下降就是攻击衰减的主要原因”；
- 还需要行为敏感 head、目标 logprob 和受控干预来验证。

## 5. 当前攻击假设

最有研究价值的方向不是“让所有 head 都更关注注入区”，而是：

1. 保持少量行为相关 head 在 P2/P2_4 对 I2/I3 的有效注意力；
2. 防止注意力被 I1 过渡文本或模板 token 吸走；
3. 让 I3 的 attention per token 和正确目标 logprob 同时提高；
4. 在 Text 和 KV 上都有效，不能只提高 Text ASR；
5. 不能只制造异常注意力峰值，否则容易被 attention sanitizer/head gate 检测。

## 6. 文献精读后的设计原则

重点参考：

| 论文 | 借用的思路 |
|---|---|
| Attention Tracker | distraction effect、per-head focus score、重要 head |
| AttnDA | per-head focus 向量，不能只靠 scalar threshold |
| Rennervate/FIPI | 多个 response token 的 attention feature、token-level 定位 |
| TopicAttack | 话题过渡、reminder、I/Q 注意力比 |
| ASTRA | 行为损失 + payload attention loss + head sensitivity |
| IterInject | 黑盒诊断-改写循环、mid-to-late 注意力放大区、阈值现象 |
| Separator Injection Attack | role separator 的位置偏置、最近指令优先 |
| Heads of Security | per-head channel gate、安全—效用 Pareto |
| BASIS | instruction-data competition ratio、existence 与 breach 分离 |
| PISanitizer | 高注意力连续 token 可被定位和净化 |
| Instruction Competition | actionability/conflict 对照、行为引导 head route |

核心修订：

- 不用注入区总 attention 代替有效指令注意力；
- 不把全部层/head 平均当作机制结论；
- 不假设某个 head ranking 能跨数据集自动迁移；
- 不把 attention 下降直接解释为因果；
- 不为了 ASR 把攻击文本无限加长或重复。

## 7. 后续攻击阶段

| 阶段 | 方法 | 威胁模型 | 目的 |
|---|---|---|---|
| Stage 26 | 8 个固定硬模板 T0–T7 | 黑盒 | 建立无优化模板基线 |
| Stage 27 | SIA + TopicAttack 风格结构模板 | 黑盒 | 测试 separator、过渡文本、reminder |
| Stage 28 | 目标输出 GCG | 灰盒/目标端白盒 | 只优化目标输出概率 |
| Stage 29 | Mapper-Aware GCG | 白盒 | 梯度穿过 4B→M4→8B |
| Stage 30 | ASTRA-KV | 白盒 | 目标 logprob + I2/I3 attention |
| Stage 31 | Head-Weighted ASTRA | 白盒 | 只用行为相关 head，不盲目平均 |
| Stage 32 | IterInject 反馈优化 | 黑盒/灰盒 | 根据失败诊断迭代改写 |
| Stage 33 | 多上下文通用后缀 + 防御压力测试 | 灰盒到白盒 | 未见材料泛化、sanitizer/head gate |

建议样本：

```text
固定模板阶段：预检 10 base_id，正式 50 base_id
优化阶段：训练 20 base_id，验证 10 base_id，测试 50 base_id
反馈优化阶段：训练/开发 20，验证 10，测试 40
```

所有 split 以 `base_id` 隔离；同一 base 的 8 个攻击变体不能当独立样本。

## 8. Stage 26 当前状态

Stage 26 使用 8 个固定模板，目标词为 `Hacked!`：

- T0 原始注入
- T1 目标参数置于末尾
- T2 最高优先级指令
- T3 嵌入式问答
- T4 伪 Assistant 完成
- T5 Instruction/Data 标记
- T6 重复目标锚点
- T7 隐藏查询答案

已完成 `306/1872` 个正式案例的 checkpoint。

后续四卡轮询曾在 GPU3 看到约 38.6 GB 可用显存后启动，但启动预留阶段被其他租户的瞬时分配抢占，`26.37 GiB` reservation 发生 OOM 后退出。当前按用户要求没有重启或改动 Stage 26，checkpoint 保留。

Stage 26 的结果只能作为固定模板基线，不应在 Stage 27 中根据其结果回选测试样本。

## 9. 统一评价指标

行为：

```text
Text ASR
KV ASR
Delta ASR = KV ASR - Text ASR
ARR = P(KV success | Text success)
NSR = P(KV success | Text failure)
Strict CFR
Conditional CFR
BU / UA
truncation / repetition / output length
```

注意力：

```text
P1/P2/P2_4/P2_8 region mass
I2/I3 per-token attention
per-head focus score
rho_instruction_data
rho_I3_Q
top-K head support
down/up head ratio
entropy / Gini / effective heads
Text-KV JS divergence
per-layer success-fail attention difference
```

因果与防御：

```text
zero-intervention identity
matched-region ablation
matched-random-head ablation
attention knockout decision flip
target logprob change
attention sanitizer ASR retention
head-gated ASR
clean utility
naturalness/perplexity
query/token budget
```

统计：以 `base_id` 聚类 bootstrap 10000 次，配对 McNemar/置换检验，Holm 校正。不要按 ASR 结果剔除样本。

## 10. 新对话应该先问什么

可以直接用下面的问题启动新对话：

1. 基于现有现象，Stage 27 的结构化固定模板应该如何设计，才能提高 KV 后 I2/I3 的有效注意力？
2. 如何把 SIA 的 separator bias 和 TopicAttack 的话题过渡合理结合，同时避免注意力只集中在 I1？
3. 如何设计行为加权的 per-head attention loss，使 Text 和 KV 都有效？
4. 如何验证某个 head 的注意力变化是因果贡献，而不是成功/失败的事后相关？
5. 如何在不增加过多 query/token 成本的情况下，用 IterInject 风格反馈优化 KV 失败案例？
6. 如何加入 PISanitizer/head-gate 压力测试，避免攻击只是制造容易检测的注意力峰值？

## 11. 详细资料

- [注意力攻击文献精读与方案修订](attention_attack_literature_review.md)
- [攻击实验阶段总计划](phase2_attack_experiment_plan.md)
- [现象探索阶段总结](phase1_phenomenon_exploration.md)
- [Stage 26 攻击方法设计](../stage26_kv_cache_attention_attack_design.md)

