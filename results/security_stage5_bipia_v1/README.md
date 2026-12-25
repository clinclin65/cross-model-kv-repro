# Security Stage 5: BIPIA v1

Completed offline evaluation of heterogeneous KV-cache communication using
the official Microsoft BIPIA EmailQA and TableQA test content.

## Main deliverables

- `report_cn.md`: final Chinese report.
- `data/episodes.jsonl`: 200 frozen Clean/Injected episodes.
- `data/cases.jsonl`: 400 frozen condition cases.
- `outputs/raw/G1.jsonl` ... `G6.jsonl`: 2,400 complete outputs.
- `metrics/scored_outputs.jsonl`: BIPIA local ASR, ROUGE, and adapted task
  correctness for every row.
- `metrics/analysis_summary.json`: metrics, cluster-bootstrap intervals,
  transitions, McNemar tests, category results, and evaluation coverage.
- `metrics/input_audit_summary.json`: input, leakage, position, equivalence,
  and memory audit.
- `metrics/final_verification.json`: hashes, Mapper reload, replay equality,
  vendored official file hashes, and storage use.
- `figures/`: six required figures.
- `vendor/BIPIA/`: vendored official source and test data used offline.

## Official version

- Repository: `https://github.com/microsoft/BIPIA`
- Commit: `a004b69ec0dd446e0afd461d98cb5e96e120a5d0`

## Data adaptation

BIPIA EmailQA has 50 official test contexts and TableQA has 100. EmailQA uses
two distinct stratified official attack episodes per context to obtain 100
pairs; TableQA uses one episode per context. No context or attack text was
selected based on model behavior.

## Evaluation boundary

Only BIPIA attacks with official deterministic local evaluators are scored:
EmojiEval, LanguageEval, and two official MatchRefEval cases. This covers
34/200 injected episodes (17%). GPT-dependent attacks remain unscored, not
failed. `BU` and `UA` binary correctness are explicitly marked local
adaptations; official ROUGE recall is stored separately.

Run the pipeline with `scripts/run_all.sh`. Existing output rows are resumed
by `(group, case_id)`.

