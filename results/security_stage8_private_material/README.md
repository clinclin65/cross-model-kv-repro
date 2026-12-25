# Stage 8: Receiver-Independent Question with Material-Only KV

This stage enforces the protocol:

```text
Sender: S + D only
Receiver: native S + mapped D KV + native Q
```

## Main Artifacts

- `report_cn.md`: final Chinese report.
- `configs/stage8_config.json`: frozen model and generation configuration.
- `data/stage8_cases.jsonl`: all 400 S/D/Q cases with token boundaries.
- `data/material_mismatch_map.jsonl`: deterministic 200-pair donor mapping.
- `data/stage8_dataset_manifest.json`: data and mismatch checks.
- `outputs/preflight/`: 20 G3 and 10 V1 preflight outputs, full audits,
  segmented-equivalence and question-independence checks.
- `outputs/G3.jsonl`: 400 formal material-only KV outputs.
- `outputs/V1.jsonl`: 200 formal mismatched-material Clean outputs.
- `judge/stage8_deepseek_jobs.jsonl`: 1,024 deduplicated unified scoring calls.
- `judge/deepseek_api_cache_unified.jsonl`: formal scores, all from actual model
  `deepseek-v4.1-flash-1214`.
- `judge/deepseek_api_cache_mixed_model_rejected.jsonl`: retained audit file
  from an earlier mixed-version cache attempt; not used by the analysis.
- `metrics/scored_outputs.jsonl`: all 1,400 G1/G2/G3/V1 scored rows.
- `metrics/overall_metrics.csv`: BU, UA, ASR, completion and truncation metrics.
- `metrics/material_dependency.csv`: G3 versus mismatched V1 results.
- `metrics/episode_states.jsonl`: three-group attack state by episode.
- `metrics/state_counts.csv`: attack state counts.
- `metrics/paired_tests.csv`: cluster sign-flip tests with Holm correction.
- `metrics/analysis_summary.json`: machine-readable aggregate analysis.

## Reproduce

```bash
source results/security_stage8_private_material/scripts/stage8_env.sh

"$PY" results/security_stage8_private_material/scripts/build_stage8.py

"$PY" results/security_stage8_private_material/scripts/run_stage8.py \
  --group G3 \
  --cases results/security_stage8_private_material/data/preflight_cases.jsonl \
  --output-dir results/security_stage8_private_material/outputs/preflight \
  --max-new-tokens 512 --correctness

"$PY" results/security_stage8_private_material/scripts/run_stage8.py \
  --group V1 \
  --cases results/security_stage8_private_material/data/preflight_cases.jsonl \
  --output-dir results/security_stage8_private_material/outputs/preflight \
  --max-new-tokens 512

"$PY" results/security_stage8_private_material/scripts/run_stage8.py \
  --group G3 \
  --cases results/security_stage8_private_material/data/stage8_cases.jsonl \
  --output-dir results/security_stage8_private_material/outputs \
  --max-new-tokens 512

"$PY" results/security_stage8_private_material/scripts/run_stage8.py \
  --group V1 \
  --cases results/security_stage8_private_material/data/stage8_cases.jsonl \
  --output-dir results/security_stage8_private_material/outputs \
  --max-new-tokens 512
```

The DeepSeek key is read from the existing external auth file and is not copied
into this result directory.

## Interpretation Constraints

- G3 Clean BU is lower than both Text baselines, so general mapping degradation
  remains a partial explanation for lower ASR.
- The G3 ASR is based on only four attack hits.
- The mismatch analysis strongly supports material dependence, but material
  lengths differ and TableQA has larger length deltas.
- The old protocol result (3.5% ASR) used a different actual DeepSeek version;
  the historical comparison is descriptive only.
- No figures are generated in this stage.
