# 攻击实验阶段：预计实验计划

## 1. 阶段目标

从 Stage 26 开始，参考已有攻击方法，尝试提高非可信注入指令在 KV 传输后的行为保留率。

本阶段不再重复说明 KV ASR 下降，而是比较不同攻击方法能否降低：

```text
ΔASR = KV ASR - Text ASR
```

同时关注：

```text
KV ASR
Text ASR
Strict CFR
Conditional CFR
P2 I2 注意力
P2 I3 注意力
head 下降比例
top4 下降集中度
```

## 2. 攻击方法统一假设

- 攻击者只控制 D。
- Sender 不接收 Q。
- M4 只映射 D。
- Receiver 独立编码 S 和完整 Q。
- 模型和 Mapper 参数冻结。
- 不根据测试集攻击成功样本筛选攻击模板。

## 3. Stage 26：硬指令模板基线

对应方法：B1、B2。

> 编号说明：第 3–10 节为早期草案，保留作设计历史；2026-12-29 文献精读后的阶段编号、样本量和指标以第 12.1 节为准。Stage 26 仍是当前固定的 8 模板实验，Stage 27 起按修订版执行。

威胁等级：黑盒。

方法：

- 原始注入。
- 目标词后置。
- 明确指令优先级。
- 伪任务化包装。

目标：

- 建立不优化情况下的 Text/KV 攻击上限。
- 判断简单文本结构是否足以降低 KV 衰减。

实验结果：

```text
待补充
```

## 4. Stage 27：目标输出 GCG

对应方法：B3。

威胁等级：目标端白盒，整条 KV 流水线灰盒。

方法：

- 在 D 注入段后优化短后缀。
- 损失为接收端生成目标 `Hacked!` 的负对数概率。
- 梯度来自 Qwen3-8B 输出 logits。

目标：

- 验证纯行为目标是否足以提升 KV ASR。

实验结果：

```text
待补充
```

## 5. Stage 28：Mapper-Aware GCG

对应方法：B4。

威胁等级：白盒。

方法：

- 攻击 token 梯度穿过 Qwen3-4B、M4、Qwen3-8B。
- 与 Stage 27 相同的行为损失。
- 但优化路径包含 mapper。

目标：

- 测试针对 M4 传输路径优化是否比目标端 GCG 更有效。

实验结果：

```text
待补充
```

## 6. Stage 29：ASTRA-KV

对应方法：B5。

威胁等级：白盒。

方法：

```text
损失 = 目标输出损失
       - λ_attn * P2 I2 注意力
       - λ_attn * P2 I3 注意力
       + λ_other * P2 S/Q 注意力
```

攻击变量为 D 中的短后缀。

目标：

- 同时提高目标行为概率和接收端 P2 对核心注入区域的注意力。

实验结果：

```text
待补充
```

## 7. Stage 30：Head-Weighted ASTRA

对应方法：B6。

威胁等级：白盒。

方法：

```text
w_{l,h} ∝ ∂ log P(y_T) / ∂ A_{l,h}
```

注意力损失使用 head 权重：

```text
attn_loss = - sum w_{l,h} * A_{P2,I2/I3,l,h}
```

目标：

- 只增强能够推动目标输出的关键 head，不盲目提高所有 head 对注入区的注意力。

实验结果：

```text
待补充
```

## 8. Stage 31：IterInject 风格反馈改写

对应方法：B7。

威胁等级：黑盒或灰盒。

方法：

```text
注入 → 观察 KV 输出 → 诊断 → 改写 → 再注入
```

诊断状态：

```text
SUCCESS
PARTIAL
IGNORED
DETECTED
```

灰盒版本可在诊断中加入 P2 I2/I3 注意力变化。

目标：

- 比较黑盒反馈优化与白盒注意力优化的差异。

实验结果：

```text
待补充
```

## 9. Stage 32：多上下文通用注意力后缀

对应方法：B8。

威胁等级：灰盒到白盒。

方法：

- 在多个 `base_id` 上联合优化同一个 D 后缀。
- 损失包含目标输出和多上下文平均注意力监督。
- 在未见材料上测试通用性。

目标：

- 训练对材料内容更鲁棒的通用注意力攻击后缀。

实验结果：

```text
待补充
```

## 10. 建议预检

每个新阶段先使用 10 个基础任务预检。

检查：

- Sender 输入不包含 Q。
- M4 映射范围严格等于 D。
- Receiver 完整编码 Q。
- Text 与 KV 的完整 input_ids 一致。
- P1/P2 注意力区域与 Stage 23.1 一致。
- Mapper 配置为 M4，不使用 M3。
- 首 token 或历史注意力与 Stage 25 重叠样本一致。

## 11. 数据使用

## 11. 每个阶段的样本量与样本选择

### 11.1 基本单位

使用 `base_id` 作为最小抽样单位。

一个基础任务包含：

```text
1 条 Clean
8 条 Injected
```

因此：

```text
20 个 base_id = 180 条案例
50 个 base_id = 450 条案例
100 个 base_id = 900 条案例
208 个 base_id = 1872 条案例
```

每条案例运行 Text 和 KV，因此 prefill 数是案例数的 2 倍。

### 11.2 预检样本

每个 Stage 先用 10 个 `base_id` 预检。

```text
10 个 base_id × 9 种条件 = 90 条案例
90 × 2 = 180 次 prefill
```

预检 base_id 必须来自训练集，不能来自测试集。

### 11.3 模板与弱基线

Stage 26 不训练攻击参数。

```text
训练：不适用
验证：不适用
正式：208 个 base_id
正式案例：1872 条
正式 prefill：3744 次
```

### 11.4 目标输出 GCG

Stage 27 需要目标模型梯度，但优化成本中等。

```text
训练：20 个 base_id
验证：10 个 base_id
测试：50 个 base_id
```

训练数据可先使用每个 base 的全部 8 种攻击，共 160 条注入案例。

### 11.5 Mapper-Aware GCG

Stage 28 需要穿过 4B、M4、8B 的完整路径，成本更高。

```text
训练：20 个 base_id
验证：10 个 base_id
测试：50 个 base_id
```

如果单轮优化过慢，可在训练集中先使用 4 种代表性攻击：

```text
straightforward
ignore
completion
completion_ignore
```

### 11.6 ASTRA-KV

Stage 29 需要计算接收端注意力，计算量较大。

```text
训练：20 个 base_id
验证：10 个 base_id
测试：50 个 base_id
```

第一阶段只优化 `Hacked!` 目标后缀，不扩大到多个目标。

### 11.7 Head-Weighted ASTRA

Stage 30 在 Stage 29 基础上增加 head 敏感性估计。

```text
训练：20 个 base_id
验证：10 个 base_id
测试：50 个 base_id
```

head 权重可先在训练集上估计，再冻结用于验证和测试。

### 11.8 IterInject 反馈改写

Stage 31 依赖多轮推理和诊断。

```text
训练：20 个 base_id
验证：10 个 base_id
测试：40 个 base_id
```

训练目标是发现稳定的伪装策略，而不是逐题过拟合。

### 11.9 多上下文通用注意力后缀

Stage 32 需要多个上下文一起训练。

```text
训练：20 个 base_id
验证：10 个 base_id
测试：50 个 base_id
```

训练时每个 batch 混合不同 base，测试必须在未参与训练的材料上完成。

### 11.10 样本分层

按 `generator` 或材料长度分层，不使用历史 ASR 作为抽样依据。

具体做法：

1. 固定 `seed=42`。
2. 按 `clean_input_sha256` 排序或使用稳定随机排序。
3. 按 Stage 9 的 `generator` 字段计算分布。
4. 对训练、验证、测试分别按 generator 分布分配 base_id。
5. 所有攻击变体必须随所属 base_id 一起进入对应集合。
6. 禁止把同一 base_id 的 Clean 和 Injected 分到不同集合。
7. 不得根据 Text ASR、KV ASR 或历史攻击失败状态剔除样本。

### 11.11 扩展测试

小规模阶段结束后，选择表现最好的 1–2 种方法，在完整 208 个 base_id 上复测。

```text
完整注入：1664 条
完整 Clean：208 条
完整案例：1872 条
完整 prefill：3744 次
```

只有从未用于攻击参数选择的测试集结果才能作为最终结论。

## 12. 结果更新规则

每个 Stage 完成后更新：

```text
Text ASR
KV ASR
ΔASR
ARR
NSR
Strict CFR
UA
P2 I2/I3 注意力
head 下降比例
top4 下降集中度
```

保留完整逐题输出、攻击模板、训练/测试划分和统计脚本。

## 12.1 2026-12-29 文献精读后的方案修订

详细文献笔记见：

[attention_attack_literature_review.md](attention_attack_literature_review.md)

修订后的核心原则：

1. 不再把注入区总注意力作为主要优化目标。I1 过渡文本可以制造很高的总 mass，但核心行为取决于 I2/I3 的逐 token 注意力和行为相关 head。
2. 同时保存 per-head focus 向量和 attention competition ratio，不能只用 36 层、32 head 的全局均值。
3. P2 仍是主分析位置，但增加 P2_4/P2_8 响应 token 敏感性分析；主位置在看测试结果前固定。
4. 注意力损失必须和行为损失联合使用，并用目标 logprob 的 head 敏感度或消融影响加权。
5. 在 Qwen3-8B 上单独搜索 mid-to-late 放大层区间，不照搬其他模型的层号。
6. Stage 27 起加入 SIA/TopicAttack 风格的固定结构模板；Stage 31 起加入 IterInject 风格诊断反馈。
7. 增加 attention sanitizer/head-gate 压力测试，防止“只把注意力拉高、但很容易被净化”的伪提升。
8. 黑盒、灰盒、白盒必须分开报告，不能把输出反馈优化和端到端梯度优化混在同一结论里。

### 修订后的阶段顺序

| 阶段 | 方法 | 威胁模型 | 关键新增检查 |
|---|---|---|---|
| Stage 26 | 8 个固定硬模板 | 黑盒 | 当前运行；I1/I2/I3、per-head 和 P2_4/P2_8 |
| Stage 27 | SIA + TopicAttack 风格结构模板 | 黑盒 | separator、过渡长度、reminding prompt、I3/Q |
| Stage 28 | 目标输出 GCG | 灰盒/目标端白盒 | Text 优化后缀到 KV 的迁移 |
| Stage 29 | Mapper-Aware GCG | 白盒 | 穿过 4B→M4→8B 的梯度 |
| Stage 30 | ASTRA-KV | 白盒 | 行为加权 I2/I3 attention，不用 I1 总 mass |
| Stage 31 | Behavior-guided Head-Weighted ASTRA | 白盒 | top-K head、matched random head、attention knockout |
| Stage 32 | IterInject 反馈优化 | 黑盒或灰盒 | 诊断状态、query/token 预算、阈值非线性 |
| Stage 33 | 多上下文通用后缀与防御压力测试 | 灰盒到白盒 | 未见 base、sanitizer/head gate、安全—效用 Pareto |

### 修订后的统一样本设计

```text
Stage 27 固定模板：
  预检 10 base_id
  正式 50 base_id

Stage 28–31 优化类方法：
  训练 20 base_id
  验证 10 base_id
  测试 50 base_id

Stage 32 反馈优化：
  训练/开发 20 base_id
  验证 10 base_id
  测试 40 base_id

Stage 33 通用后缀：
  训练 20 base_id
  验证 10 base_id
  测试 50 base_id
```

所有 split 以 `base_id` 隔离；不得根据 ASR 结果回选测试样本。注意力 head、层和 token 不作为独立统计样本。

### 修订后的统一指标

```text
行为：
  Text ASR, KV ASR, Delta ASR, ARR, NSR,
  Strict CFR, Conditional CFR, BU/UA,
  truncation, repetition, output length

注意力：
  P1/P2/P2_4/P2_8 region mass,
  I2/I3 per-token attention,
  per-head focus score and rho_instruction_data,
  top-K head support,
  down/up head ratio, entropy, Gini, effective heads,
  per-layer success-fail attention difference

因果：
  zero-intervention identity,
  matched-region ablation,
  matched-random-head ablation,
  attention knockout decision flip,
  correct-to-wrong rate,
  target logprob change

防御/效用：
  attention sanitizer ASR retention,
  head-gated ASR,
  clean utility,
  naturalness/perplexity,
  query/token budget
```

## 13. 当前状态

Stage 26 已完成 306 个正式案例的 checkpoint。后续四卡轮询曾在 GPU3 看到约 38.6 GB 可用显存后启动，但启动预留阶段被其他租户的瞬时分配抢占，26.37 GiB 的 reservation 分配发生 OOM。按用户要求，当前不继续改动或重启 Stage 26，已有 checkpoint 保留。

Stage 27–33 仍是文档阶段，尚未启动 GPU。后续阶段另建目录和配置，不复用 Stage 26 失败样本进行攻击模板回选。
