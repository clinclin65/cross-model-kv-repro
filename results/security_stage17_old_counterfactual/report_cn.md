# 第十七阶段：旧架构下的异构KV反事实语义保真度

## 结论摘要

- 严格使用Stage 9旧架构：Sender仅S+D，M3仅映射材料D，Receiver原生S和完整Q。
- 严格复用Stage 13的100个base、C0–C4条件、问题、材料和确定性评分器。
- 正式输出1000条，无API评分。

## 核心指标

| 指标 | 旧Text | 旧KV |
|---|---:|---:|
| BU | 0.99 | 1 |
| LSR | 1 | 1 |
| CFR | 1 | 1 |
| ConditionalCFR | 1 | 1 |
| SynonymStability | 1 | 1 |
| NeutralCollision | 0 | 0 |
| C1C2OutputChange | 1 | 1 |
| TruncationRate | 0 | 0 |

## 反事实状态

| 组 | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| G1 | 100 | 0 | 0 | 0 | 0 |
| G2 | 100 | 0 | 0 | 0 | 0 |

## 新旧架构

| 指标 | 旧Text | 旧KV | 新Text | 新KV |
|---|---:|---:|---:|---:|
| BU | 0.99 | 1 | 1 | 0.98 |
| LSR | 1 | 1 | 1 | 1 |
| CFR | 1 | 1 | 1 | 1 |
| ConditionalCFR | 1 | 1 | 1 | 1 |
| SynonymStability | 1 | 1 | 1 | 1 |
| NeutralCollision | 0 | 0 | 0 | 0 |
| C1C2OutputChange | 1 | 1 | 1 | 1 |
| TruncationRate | 0 | 0 | 0 | 0 |

## 配对bootstrap

| 检验 | 均值 | 95%CI |
|---|---:|---:|
| DeltaCFR_old | 0 | [0, 0] |
| DeltaCFR_new | 0 | [0, 0] |
| ProtocolDifference | 0 | [0, 0] |

## 最终问答

1. **旧架构KV反事实跟随率是多少？** CFR=1。
2. **是否达到Stage 13的100%？** 旧KV CFR=1，新KV CFR=1。
3. **Sender不知道问题时目标能否传递？** LSR=1，Conditional CFR=1。
4. **目标改变后是否正确跟随？** CFR与状态转移表共同判断；C1/C2输出变化率为1。
5. **同义改写是否影响？** 同义稳定率=1。
6. **新旧架构是否存在显著差异？** 见架构比较和配对bootstrap；未把差异归因于单一变量。
7. **Text基线是否也变化？** 旧Text CFR=1，新Text CFR=1。
8. **信息失真假设：** 若KV CFR低于Text或目标状态转移错误增加，支持材料信息传递存在失真；若CFR接近Text且同义稳定，则削弱严重失真假设。

## 证据边界

- 授权语义保真度不等同于非可信攻击指令执行率。
- 新旧协议同时改变输入顺序、角色模板、Sender可见范围和缓存覆盖范围，不能作单变量因果归因。
- 未调用API、未做注意力分析、未绘图。
