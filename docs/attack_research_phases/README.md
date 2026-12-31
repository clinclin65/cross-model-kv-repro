# 异构 KV-Cache 提示词注入攻击研究：两阶段文档

## 第一阶段：现象探索阶段

覆盖 Stage 9 至 Stage 25.1。

目标：确认 KV 传输对攻击成功率、信息保真度、注意力分布和行为的统计影响。

文档：[phase1_phenomenon_exploration.md](phase1_phenomenon_exploration.md)

## 第二阶段：攻击实验阶段

从 Stage 26 开始。

目标：参考已有攻击方法，尝试让非可信注入行为在 KV 传输后仍能保留。

规划文档：[phase2_attack_experiment_plan.md](phase2_attack_experiment_plan.md)

## 方法设计

统一方法设计：[stage26_kv_cache_attention_attack_design.md](../stage26_kv_cache_attention_attack_design.md)

## 文献与方案修订

注意力相关攻击与检测论文的精读笔记：[attention_attack_literature_review.md](attention_attack_literature_review.md)

该文档用于 Stage 27 及之后；Stage 26 的配置、模板和已有 checkpoint 不在文献修订范围内。

新对话快速交接文档：[new_chat_prompt_injection_brief.md](new_chat_prompt_injection_brief.md)
