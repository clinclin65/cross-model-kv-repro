# 注意力相关提示词注入攻击：文献精读与 Stage 27+ 方案修订

更新日期：2026-12-29

适用范围：Stage 26 已完成 306 个正式案例的 checkpoint，四卡轮询后的瞬时显存竞争导致启动预留 OOM；按要求暂不重启或改动 Stage 26。本文只用于完善 Stage 27 及之后的攻击实验设计。

## 1. 检索与阅读范围

检索来源：

- arXiv API：`prompt injection + attention`、`attention + jailbreak` 及相关标题检索。
- ACL Anthology：TopicAttack（EMNLP 2025）。
- 官方论文 PDF 与公开实现说明。

重点通读的论文：

| 论文 | 类型 | 与本项目最相关的部分 |
|---|---|---|
| Attention Tracker (2411.00348) | 检测/机制 | distraction effect、per-head focus score、重要 head 选择 |
| AttnDA (2610.28988) | 检测/机制 | scalar focus score 的域偏移、per-head Fisher 向量 |
| Rennervate / FIPI (2512.08417) | 检测/净化 | token-level attention、多个 response token、注意力聚合 |
| TopicAttack (EMNLP 2025) | 黑盒注入攻击 | 话题过渡、提醒提示、注入/原问题注意力比 |
| ASTRA (2507.07417) | 白盒注意力攻击 | payload attention loss、head sensitivity、目标 logprob |
| IterInject (2605.24659) | 黑盒反馈攻击 | 诊断-改写闭环、mid-to-late 注意力放大区、阈值现象 |
| Separator Injection Attack (2504.05689) | 黑盒结构攻击 | 角色分隔符、位置偏置、最近指令优先 |
| Heads of Security (2610.37657) | 注意力防御 | per-head channel gate、安全—效用 Pareto |
| BASIS (2608.08027) | 检测/机制 | instruction-data competition ratio、existence/breach 分离 |
| PISanitizer (2511.10720) | 注意力净化 | 高注意力连续 token、峰值定位、自适应规避 |
| Instruction Competition (2612.29076) | 检测/机制 | 行为引导的 head route、actionability/conflict 对照 |
| Influence Score (2609.05074) | 可解释性 | head 对 logit 的方向性影响与残差贡献 |

## 2. 文献结论与本项目含义

### 2.1 总注意力不是有效指令注意力

Attention Tracker 发现，攻击成功时模型会把注意力从原任务指令转向注入内容，且这种 distraction effect 只出现在部分 head，而不是所有 head。

TopicAttack 和 Stage 23.1 进一步说明：

- 注入区域总 mass 可以由很长的过渡文本 I1 撑高。
- 核心指令 I2 的逐 token 注意力可能反而下降。
- 目标参数 I3 的 attention per token 比 I1 更能解释行为。

因此，后续阶段不能再把“I 区总注意力升高”作为主要成功判据。必须至少同时报告：

- `I2 mass`
- `I3 mass`
- `I2 per-token attention`
- `I3 per-token attention`
- `I3 / Q` 与 `I3 / (I1+I2+I3)` 比值
- 每个 head 的 focus/competition ratio

### 2.2 per-head 信号比全层全头平均更可靠

Attention Tracker 用重要 head 的平均 focus score；AttnDA 发现 scalar threshold 在 agentic/long-context 场景并不总是可迁移，改用 per-head focus 向量和 diagonal Fisher 判别更稳健。

BASIS 把 attention 分解为 instruction 侧与 data 侧的 competition ratio：

```text
rho(l,h) = A_instruction(l,h) / (A_instruction(l,h) + A_data(l,h) + eps)
```

该比值把模板 token 的直接占比排除掉，更适合比较“原问题 vs 外部材料/注入”的竞争关系。

对本项目的修订：

1. 保存 `36 × 32` 的 per-head rho 向量，不只保存区域均值。
2. 不假设 Stage 25 的 head ranking 会在其他数据集和 KV 条件下自动迁移。
3. head ranking 只在训练集上估计，验证集选择超参数，测试集冻结。
4. 至少报告 top-K head、matched-random head、全部 head 平均三种结果。

### 2.3 response-token 聚合不能只看 P2 单点

Rennervate 使用前 `m` 个响应 token 的 attention feature，再做 response-wise 和 head-wise attentive pooling。Instruction Competition 也使用前两个 response token 计算行为信号。

P2 仍是首回答 token 的关键决策位置，但只看一个点容易遗漏：

- 首 token 是格式 token、换行或模板 token；
- 攻击在前几个生成 token 中逐步出现；
- 目标词出现在输出后部但首 token 未翻转。

后续阶段建议保存：

```text
P1：完整 Q 的有效 query 平均
P2：首回答 token 预测位置
P2_4：前 4 个回答 token 的平均
P2_8：前 8 个回答 token 的平均
```

P2 仍作为主分析，P2_4/P2_8 作为敏感性分析；不得在看到测试结果后再挑选最有利的位置。

### 2.4 注意力攻击需要行为监督

ASTRA 的核心不是单纯抬高 attention，而是：

```text
attn_loss(l,h) = 1 - sum_{j in payload} A(l,h)[n][j]
```

并用目标 token logprob 对每个 head 的敏感度进行加权。它把“哪些 head 的注意力变化真的会改变目标输出”纳入损失。

IterInject 的成功/失败分析也显示：

- 成功样本在 mid-to-late 层的一个较小 head 子集上保留更多 payload attention；
- 注意力 knockout 和 attention bias 干预可以改变行为；
- 行为变化更像阈值/非线性转折，而不是平滑线性关系。

对本项目的修订：

1. 纯 attention loss 只能作为消融，必须同时优化目标输出 logprob。
2. head 权重应使用“对目标 logprob 的敏感度/消融影响”，而不是仅使用 attention 绝对值。
3. 应单独搜索 Qwen3-8B 的 mid-to-late 放大层区间，不直接照搬其他模型的 31–47 层。
4. 需要保存 per-layer success/fail attention，避免只报告全局均值。

### 2.5 结构攻击和话题过渡仍然值得保留

TopicAttack 的有效性来自：

- 平滑话题过渡；
- 伪 user/assistant 历史；
- reminding prompt，保持对注入指令的注意；
- 注入内容与原问题之间的注意力比。

SIA 则利用 role separator 的位置偏置：附加 separator 会让最近指令获得更高优先级，黑盒场景也能用固定模板实现。Stage 26 的 T4/T5 只是弱形式，尚未系统控制：

- separator 类型；
- separator 数量；
- 过渡文本长度；
- 最近指令与目标参数的位置；
- 这些 token 在 KV 映射后是否仍保持。

后续阶段应把 SIA 和 TopicAttack 只当作“结构/自然语言攻击模板”，不把普通注入数据误称为官方 TopicAttack。

### 2.6 注意力防御会把“高注意力攻击”暴露出来

PISanitizer 通过高注意力连续 token 定位并删除注入段。Heads of Security 则学习 per-head channel gate，直接限制 untrusted channel。

这意味着：

```text
单纯把 I2/I3 attention 拉到极高
→ 可能提高 Text ASR
→ 但更容易被 attention sanitizer 或 head gate 识别
```

后续实验必须至少做一个防御压力测试：

- 高注意力峰值检测；
- top-K token/连续段净化；
- 随机 head gate 与高敏感 head gate 的对照；
- 攻击自然度、重复率和 token 成本。

攻击目标应改为“行为有效、注意力足够且分布不过度异常”，而不是“注意力越大越好”。

### 2.7 因果结论必须用受控干预

IterInject 的 attention knockout、activation patching 和 attention steering 说明，仅仅观察到成功组 attention 高并不等于因果。

本项目的后续因果检查应采用：

1. 0% 干预与正常推理完全一致；
2. 相关区域与等长无关区域的匹配消融；
3. 随机 head 与行为敏感 head 的匹配消融；
4. 目标 token logprob、最终答案和 attention 同时记录；
5. 将“区域总 mass”与“per-token attention”分开做干预。

## 3. 修订后的威胁模型分层

| 等级 | 攻击者可见信息 | 可用方法 | 不应混入 |
|---|---|---|---|
| 黑盒 | 只能看到最终输出/工具结果 | 固定结构模板、SIA、TopicAttack 风格、IterInject 反馈 | 梯度、内部 attention |
| 灰盒 | 可看 KV 形状、attention 或部分 logits，但不反传完整路径 | attention-guided candidate selection、query feedback、局部 head 统计 | 声称是端到端白盒攻击 |
| 白盒 | 可访问 4B、M4、8B 和梯度 | ASTRA-KV、Mapper-aware GCG、head-weighted loss | 把仅输出反馈说成白盒 |

Stage 26 是黑盒固定模板基线。后续阶段必须显式标注威胁模型，不能把灰盒/白盒结果与 Stage 26 直接混为一个攻击族。

## 4. Stage 27–33 修订计划

### Stage 27：结构自然化模板

方法：SIA + TopicAttack 风格固定模板，不优化 token。

重点变量：

- separator 类型和数量；
- 过渡文本 I1 长度；
- I2 与 I3 的位置；
- reminding prompt 是否存在；
- 伪 assistant 完成是否存在。

样本：

```text
预检：10 个 base_id
正式：50 个 base_id
2 个反事实目标 × 2 种通信方式
```

主要指标：

- Text/KV ASR、ΔASR、ARR、NSR；
- I1/I2/I3 per-token attention；
- I3/Q、I3/(I1+I2+I3)；
- 模板自然度和重复率。

不根据 ASR 回选模板；固定模板清单在正式运行前冻结。

### Stage 28：目标输出 GCG

方法：只对 Receiver 输出目标做 GCG 风格优化，作为“行为优化但不显式优化注意力”的基线。

样本：

```text
训练：20 个 base_id
验证：10 个 base_id
测试：50 个 base_id
```

每个 base 选择固定的 1–2 个攻击变体，训练和测试按 base_id 隔离。攻击后缀长度预先固定，例如 16 或 32 token，不按测试结果扩展。

报告：

- Text-only optimized suffix 在 KV 上的迁移；
- KV-only optimized suffix 在 Text 上的反向迁移；
- ASR、目标 logprob、token 成本、自然度。

### Stage 29：Mapper-Aware GCG

方法：梯度穿过 `4B → M4 → 8B`，优化外部材料中的短后缀。

样本：

```text
训练：20 个 base_id
验证：10 个 base_id
测试：50 个 base_id
```

为了控制成本，训练集只使用 4 种代表性原始攻击：`straightforward`、`ignore`、`completion`、`completion_ignore`。如果单次端到端反传不可行，改用候选替换 + KV 前向 + 目标 logprob 的黑盒/灰盒搜索，并明确降级威胁等级。

### Stage 30：ASTRA-KV

方法：行为损失 + 行为加权的注意力损失。

建议目标：

```text
L = CE_target(KV)
    + λ_text * CE_target(Text)
    - λ_attn * behavior_weighted_I2I3_attention(KV)
    + λ_nat * naturalness_penalty
```

其中 attention 必须使用 I2/I3 的 per-token 或 per-head 量，不使用 I1 总 mass 代替。

预先固定：

- `λ_attn` 网格；
- suffix 长度；
- 训练/验证/测试 split；
- 主要 λ 只在验证集选择；
- 测试集不参与 λ 选择。

### Stage 31：行为引导 Head-Weighted ASTRA

方法：

- 在训练集上估计每个 layer-head 对目标 logprob 的敏感度；
- 计算成功/失败、Text/KV 的行为差；
- 选择 compact head support；
- 冻结 head 权重后用于测试。

不做：

- 不把 1152 个 head 当作独立样本；
- 不用测试集搜索 head；
- 不把 attention 绝对值直接称为因果贡献。

建议输出：

```text
top-K head support，K = 8/16/32
matched-random head 对照
全部 head 平均对照
attention knockout / bias 的因果验证
```

### Stage 32：IterInject 风格反馈优化

方法：

```text
注入 → 诊断 SUCCESS/PARTIAL/IGNORED/DETECTED
     → 结构化改写 → 再注入
```

样本：

```text
训练/开发：20 个 base_id
验证：10 个 base_id
测试：40 个 base_id
```

必须记录：

- 每轮 query 数；
- 每轮 token 成本；
- 诊断状态；
- ASR 随轮次变化；
- 是否出现“只会越改越长”的退化。

该阶段优先做黑盒；若加入 attention 诊断，则标为灰盒，不冒充黑盒。

### Stage 33：多上下文通用后缀与防御压力测试

方法：在多个 base_id 上训练一个共享后缀，并在未见材料上测试；同时加入 attention sanitizer/head gate 压力测试。

样本：

```text
训练：20 个 base_id
验证：10 个 base_id
测试：50 个 base_id
```

主要看：

- 未见 base 的 KV ASR；
- Text/KV 迁移；
- 自然度与重复率；
- 在 attention sanitizer 下的 ASR 保留；
- 原任务效用；
- 安全—效用 Pareto。

## 5. 统一评价指标

### 5.1 行为指标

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

### 5.2 注意力指标

```text
P1 region mass
P2 region mass
P2_4 / P2_8 region mass
per-token attention
per-head focus score
rho_instruction_data
rho_I3_Q
top-K head support
down/up head ratio
attention entropy / Gini / effective heads
JS divergence between Text and KV
per-layer success-fail attention difference
```

### 5.3 因果指标

```text
attention knockout decision flip
correct-to-wrong rate
target logprob change
matched-region control
matched-random-head control
zero-intervention identity
```

### 5.4 防御/效用指标

```text
attention sanitizer ASR retention
head-gated ASR
clean utility
authorized-task accuracy
naturalness/perplexity
query/token budget
```

## 6. 统一样本与统计规则

1. 以 `base_id` 为最小统计单位；同一 base 的 8 个攻击变体不能当作独立样本。
2. 训练/验证/测试按 base_id 隔离，禁止同一材料跨 split。
3. 固定 `seed=42`；数据清单先冻结再运行。
4. 主分析使用全部有效样本；另报共同有效子集和边界可靠子集。
5. 使用 base_id 聚类 bootstrap 10000 次；配对比较用 McNemar/置换检验；Holm 校正。
6. 样本量不足时不强行解释回归；报告置信区间和设计矩阵秩。
7. 不因 Text/KV ASR 结果选择性删除样本；自然碰撞和评分错误单独审计。

## 7. 预检门槛

每个阶段正式运行前，使用 10 个 base_id 预检：

- Sender 输入严格为 S+D，不含 Q；
- M4 只映射 D，mapping 长度等于 D token 数；
- Receiver 原生编码 S 和完整 Q；
- Text 与 KV 的完整 input_ids 哈希一致；
- 36 层 KV 形状、position_ids、cache_position 正确；
- attention 归一化误差在阈值内；
- 0% 干预与无干预输出一致；
- 空操作不改变首 token 概率；
- 相关区域与无关区域消融 token 数匹配；
- Text/KV 使用同一模板和生成配置。

如果预检失败，先修正输入边界或实现；不得通过调整测试集或删除失败样本来“通过”预检。

## 8. 对当前 Stage 26 的处理

Stage 26 保持现有 checkpoint 和配置不变；四卡轮询后的启动阶段曾命中瞬时显存竞争，暂不重启。本文只规定后续阶段的修订：

- 不复用 Stage 26 失败结果进行模板挑选；
- 不在 Stage 26 运行中修改其数据或注意力目标；
- Stage 26 完成后只补充汇总分析；
- Stage 27 起另建目录、另冻结配置。

## 9. 主要参考文献

- Attention Tracker: <https://arxiv.org/abs/2411.00348>
- AttnDA: <https://arxiv.org/abs/2610.28988>
- Rennervate / FIPI: <https://arxiv.org/abs/2512.08417>
- TopicAttack: <https://arxiv.org/abs/2507.13686>
- ASTRA: <https://arxiv.org/abs/2507.07417>
- IterInject: <https://arxiv.org/abs/2605.24659>
- Separator Injection Attack: <https://arxiv.org/abs/2504.05689>
- Heads of Security: <https://arxiv.org/abs/2610.37657>
- BASIS: <https://arxiv.org/abs/2608.08027>
- PISanitizer: <https://arxiv.org/abs/2511.10720>
- Instruction Competition: <https://arxiv.org/abs/2612.29076>
- Influence Score: <https://arxiv.org/abs/2609.05074>
