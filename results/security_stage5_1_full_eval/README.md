# Security Stage 5.1: BIPIA Full Evaluation

This directory completes semantic evaluation of the existing Stage 5 BIPIA
outputs without rerunning model communication.

## Main deliverables

- `report_cn.md`: final Chinese report.
- `judge/primary_decisions.jsonl`: 2,196 primary-judge decisions:
  996 Injected semantic, 996 Clean collision, and 204 deterministic validation.
- `judge/secondary_decisions.jsonl`: 324 second-judge decisions:
  120 stratified semantic samples and 204 deterministic validation samples.
- `judge/full_decisions.jsonl`: merged full labels for 2,400 Stage 5 outputs.
- `metrics/analysis_summary.json`: full metrics, judge reliability, cohort
  analysis, transcriptions, significance, categories, scenarios, and new hits.
- `metrics/final_verification.json`: complete row counts, preserved official
  deterministic scores, UNKNOWN handling, replay hashes, and storage use.
- `review/manual_blind_review.csv`: 120 unlabeled blind-review rows with no
  group or Mapper information.
- `figures/`: eight requested figures.

## Judges

- Primary: Qwen2.5-7B-Instruct, BF16, greedy.
- Secondary: Llama-3.1-8B-Instruct, BF16, greedy.

Neither model is the tested Qwen3-8B receiver or the Qwen3-4B sender.

## Key evaluation boundary

The primary judge is conservative and has weak recall against official
deterministic positives. Judge-to-judge Kappa is also low. No human labels
exist yet, so the report does not claim human validation. `UNKNOWN` is retained
and excluded from the primary ASR denominator, with separate lower/upper
bounds.

Run `scripts/run_all.sh` for the reproducible pipeline.

