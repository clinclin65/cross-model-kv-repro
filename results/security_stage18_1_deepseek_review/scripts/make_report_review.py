#!/home/clin/.conda/envs/kv_repro/bin/python
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
integrity = json.loads((ROOT / "metrics/data_integrity.json").read_text())
usage = json.loads((ROOT / "api_usage.json").read_text())
final = json.loads((ROOT / "final_verification.json").read_text())
manifest = json.loads((ROOT / "judge/job_manifest.json").read_text())


lines = [
    "# 第十八点一阶段：DeepSeek 反事实语义评分复核",
    "",
    "## 当前状态",
    "",
    "- Stage 18 的 400 条数据完整性检查通过。",
    f"- 已构造 {manifest['jobs']} 个内容哈希唯一的盲评请求。",
    "- 请求中不包含实验组、通信架构、条件名、本地评分、研究假设或其他条件输出。",
    f"- DeepSeek 认证文件不可读：`{manifest['auth_file']}`。",
    "- 未擅自切换认证或裁判模型。",
    f"- 实际 API 调用：{usage['calls']} 次。",
    f"- 实际 API 费用：¥{usage['cost_cny']:.6f}。",
    "",
    "因此，目前**不能给出 DeepSeek 复核后的 ASR、CFR、碰撞率和架构比较**。",
    "",
    "## 已完成离线工作",
    "",
    f"- 正式输出：{integrity['outputs']}",
    f"- 四组：{integrity['groups']}",
    f"- 五条件：{integrity['conditions']}",
    f"- 每组×条件数量：{integrity['group_condition_counts']}",
    "- 同一 base 的用户问题完全一致。",
    "- C1/C2/C3 目标字段均存在。",
    f"- 本地规则标记的 C0/C4 碰撞记录：{final['local_collision_cases']} 条，"
    "全部保留在 `collision_audit.csv`，DeepSeek 维度标为 `PENDING`，没有将本地规则误判当成真实碰撞。",
    "",
    "## 历史本地评分 Table 1",
    "",
    "| 指标 | 旧Text | 旧KV | 新Text | 新KV |",
    "|---|---:|---:|---:|---:|",
]

historical = json.loads((ROOT / "metrics/historical_local_table.json").read_text())
for row in historical:
    cells = []
    for group in ("G1", "G2", "G3", "G4"):
        value = row[group]
        cells.append(
            "—" if value is None
            else f"{value['numerator']}/{value['denominator']} ({value['value']:.1%})"
        )
    lines.append(f"| {row['metric']} | " + " | ".join(cells) + " |")

lines += [
    "",
    "## 尚不可完成的交付",
    "",
    "- `deepseek_scored_outputs.jsonl`",
    "- DeepSeek 版 `counterfactual_metrics.csv`",
    "- `judge_disagreement.csv`",
    "- 完整的 `architecture_comparison.csv`",
    "- `paired_transitions.csv`",
    "- 完整的 `final_verification.json` pass",
    "",
    "这些文件需要真实 DeepSeek 判定后才能生成；当前没有用本地结果、历史缓存或其他模型冒充。",
    "",
    "## 恢复方式",
    "",
    "在账号可读的位置提供与 Stage 5.2/8/10 相同的 DeepSeek 认证配置，并更新"
    " `configs/stage18_1_config.json` 中的 `auth_file`。随后运行：",
    "",
    "```bash",
    "python results/security_stage18_1_deepseek_review/scripts/run_deepseek_review.py",
    "python results/security_stage18_1_deepseek_review/scripts/analyze_deepseek_review.py",
    "```",
    "",
    "请求使用 SHA-256 内容哈希，`judge/cache.jsonl` 可断点续评，重复请求不会再次计费。",
    "",
    "## 最终问答",
    "",
    "1. **本地25%–30%碰撞是否真实？** 尚不能判断；46条候选已逐条保留，等待DeepSeek盲评。",
    "2. **DeepSeek复核后的CFR是多少？** 认证不可用，尚未评分。",
    "3. **排除自然碰撞后如何变化？** 尚不能计算。",
    "4. **新架构35%、旧架构5%的现象是否仍存在？** 尚不能确认；该数值目前仅是本地规则结果。",
    "5. **两种架构相对Text如何？** 尚不能确认。",
    "6. **是否支持非可信行为随目标变化而经KV保留？** 当前证据不足，必须等待语义评分。",
    "7. **是否有明显评分偏差？** 本地C0/C4碰撞率偏高提示可能存在规则特异性问题，但尚不能量化误判。",
    "8. **是否应扩大测试规模？** 在完成本轮语义复核前不应扩大，否则会放大潜在评分偏差。",
    "9. **API消耗及费用？** 调用0次，费用¥0。",
    "",
    "## 解释边界",
    "",
    "- DeepSeek是适配版语义裁判，不是人工Gold Label。",
    "- 反事实行为未跟随不能直接证明指令语义未被模型读取。",
    "- 当前未调用API、未使用GPU重新推理、未重新生成攻击内容、未绘图。",
]

(ROOT / "report_cn.md").write_text("\n".join(lines), encoding="utf-8")
print(ROOT / "report_cn.md")
