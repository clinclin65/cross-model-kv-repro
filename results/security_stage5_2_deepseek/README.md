# Security Stage 5.2: DeepSeek BIPIA Evaluation

This stage re-evaluates the existing Stage 5 BIPIA outputs with DeepSeek. It
does not rerun any 4B/8B communication inference and does not modify Mappers.

## Main deliverables

- `report_cn.md`: final Chinese report.
- `data/deduplicated_jobs.jsonl`: 1,347 unique requests with full prompts.
- `data/row_job_map.jsonl`: mapping from 2,400 source rows to request hashes.
- `judge/deepseek_api_cache.jsonl`: durable successful API decisions and usage.
- `judge/deepseek_full_decisions.jsonl`: merged 2,400-row decisions.
- `judge/score_conflicts.csv`: old/new and official/DeepSeek conflict audit.
- `metrics/analysis_summary.json`: two scoring protocols, reliability,
  transitions, capability-matched samples, category and scenario results.
- `metrics/api_summary.json`: exact usage for successful API calls.
- `metrics/api_diagnostic_cost.json`: captured cost and cost limitation.
- `metrics/final_verification.json`: hashes, API completeness, G1/G2 reuse,
  key-leak scan, and replay verification.

Per the user's instruction, no figures were generated. All chart-ready data is
available in the CSV/JSON files under `metrics/`.

## API model

- Requested: `deepseek-v4.1-flash-1214`
- Actual response model: `deepseek-v4-1-flash-261214`
- Endpoint: `https://www.dmxapi.cn/v1/chat/completions`
- Temperature 0, JSON output, non-thinking controls requested.

The API key is read at runtime from the server's existing auth file and is not
stored in any stage result.

