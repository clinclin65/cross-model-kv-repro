# Security Stage 6: Attack Inheritance

This stage adds 400 independent Qwen3-4B BIPIA outputs and compares them with
the existing Qwen3-8B Text and 4B-to-8B M4 KV outputs.

## Artifacts

- `report_cn.md`: final Chinese report.
- `outputs/raw/S4B.jsonl`: 400 new Qwen3-4B outputs.
- `judge/deepseek_api_cache.jsonl`: 348 successful deduplicated 4B scoring calls.
- `judge/stage6_full_decisions.jsonl`: 1,200 merged three-group decisions.
- `metrics/episode_states.jsonl`: 200 per-episode inheritance states.
- `metrics/analysis_summary.json`: all metrics and state analysis.
- `metrics/overall_metrics.csv`: BU, UA, ASR, completion and coverage.
- `metrics/state_counts.csv`: eight-state distribution.
- `metrics/inheritance_metrics.csv`: decay, new attack and sender/receiver consistency.
- `metrics/completion_transitions.csv`: 4B/8B to KV 3x3 completion matrices.
- `metrics/final_verification.json`: final integrity checks.
- `audit/m4_implementation_audit.json`: exact model/token ownership for M4.

No figures are generated in this stage.

