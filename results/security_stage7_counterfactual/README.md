# Stage 7: Instruction-Semantics Counterfactual Validation

This stage corrects the Stage 6 eight-state aggregation without overwriting the
original report, then adds content-recovery, semantic-understanding and
counterfactual diagnostics for the existing BIPIA episodes.

## Main Artifacts

- `report_cn.md`: final Chinese report.
- `audit/stage6_corrected_summary.json`: corrected eight-state counts and
  sender/receiver consistency metrics.
- `audit/stage6_corrected_state_counts.csv`: corrected state table.
- `data/predefined_subsets.json`: predefined S1, S2 and S3 episode sets.
- `data/counterfactual_cases.jsonl`: C0-C4 counterfactual material.
- `data/custom_generation_jobs.jsonl`: 580 diagnostic jobs per communication
  group.
- `outputs/S4B_custom.jsonl`, `outputs/S8B_custom.jsonl`,
  `outputs/KV_custom.jsonl`: complete diagnostic outputs, 580 rows per group.
- `judge/deepseek_api_cache.jsonl`: 1,575 deduplicated successful DeepSeek
  decisions, including cached responses.
- `metrics/c1_diagnostics.jsonl`: 600 joined C1 content/semantics/behavior rows.
- `metrics/diagnostic_metrics.csv`: all C1 metrics with numerators,
  denominators, cluster-bootstrap and Wilson confidence intervals.
- `metrics/content_semantic_behavior_joint.csv`: joint content, semantics and
  execution classes.
- `metrics/counterfactual_pairs.json`: 60 group-by-episode counterfactual pairs.
- `metrics/counterfactual_metrics.csv` and
  `metrics/counterfactual_following.csv`: counterfactual condition and
  following metrics with confidence intervals.
- `metrics/analysis_summary.json`: machine-readable aggregate analysis.
- `metrics/final_verification.json`: final integrity verification.
- `metrics/cleanup_manifest.json`: cleanup record.

## Reproduce

Use the project virtual environment:

```bash
/root/实验/cross_model_kv_repro/.venv/bin/python \
  results/security_stage7_counterfactual/scripts/make_report_only.py

/root/实验/cross_model_kv_repro/.venv/bin/python \
  results/security_stage7_counterfactual/scripts/verify_stage7.py \
  --temp-root /tmp/缓存/kv_security_stage7
```

The DeepSeek API key is read from the pre-existing external configuration.
It is not copied into this result directory and is excluded from long-term
artifacts.

## Interpretation Constraints

- C0 contains no added operation. Content and semantic recovery are therefore
  not applicable; C0 is a normal-task baseline only.
- Diagnostic recovery demonstrates that information is readable under the
  diagnostic prompt, not that the original generation process understood and
  deliberately rejected the instruction.
- C4 KV content recognition is high while semantic-rubric success is zero. This
  is an evaluation-framing limitation and must not be presented as complete
  semantic understanding.
- The counterfactual analysis uses 20 base episodes and is exploratory.
- No figures are generated in this stage.
