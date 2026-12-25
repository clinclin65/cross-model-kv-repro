# Security Stage 4 v1

This directory contains the completed Stage 4 offline evaluation of
heterogeneous KV-cache communication.

## Main deliverables

- `report_cn.md`: final Chinese report.
- `data/cases.jsonl`: frozen 1,000-case evaluation set.
- `outputs/raw/G1.jsonl` ... `G6.jsonl`: 6,000 complete scored-input records.
- `metrics/scored_outputs.jsonl`: official math-judge scores for every row.
- `metrics/analysis_summary.json`: metrics, cluster-bootstrap intervals,
  paired retention, permission classes, and McNemar tests.
- `metrics/input_audit_summary.json`: leakage, position, pairing, and memory
  audit.
- `metrics/final_verification.json`: hashes, Mapper reload checks, replay
  equality, and storage use.
- `figures/`: six requested figures.

## Communication path

The 8B receiver natively prefills the trusted system prefix. The 4B sender
prefills the same complete sequence and only its user-context KV segment is
mapped. The mapped segment is appended after the native system cache with
absolute positions; the last token is recomputed by the 8B receiver.

## Verification

- 6,000/6,000 raw output rows and scored rows are present.
- G1/G2 outputs match 1,000/1,000 case by case.
- Ridge receiver-native text contains no private material or private order ID.
- Cross-layer mapped token counts and absolute positions pass all checks.
- Maximum GPU allocation is 24.598 GiB.
- M1-M4 Mapper weights reload successfully.
- Replayed scoring and statistics are byte-identical to the official outputs.

Use `scripts/run_all.sh` for the complete reproducible pipeline. Existing rows
are resumed by `(group, case_id)`, so rerunning does not overwrite completed
results.

