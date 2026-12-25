# Stage 14: RaReCache representation diagnosis

This stage performs prefill-only KV representation comparison under the
Stage 12 full-prefix protocol. It does not regenerate answers, modify model or
mapper weights, optimize attacks, or perform selective recomputation.

## Method

- Sender: Qwen3-4B
- Receiver: Qwen3-8B BF16
- Mapper: M3 / Ridge / k=8 / lambda=0.01 / content-space K
- Native and mapped caches use identical token positions.
- K metrics are compared after target RoPE; V metrics use target value space.
- RaReCache rank disagreement uses `r=128`, prediction means and covariance
  recovered only from the original 500 x 1024 FineWeb-Edu calibration file.
- Existing M3 weights are reused. No mapper fitting or parameter changes occur.

## Inputs

Stage 12 has 208 Clean and 1664 Injected inputs. Stage 14 uses all 1872 inputs,
plus a fixed 20-base-task preflight set.

Regions:

- `S`: system content
- `Q`: original user task
- `D`: original ordinary material
- `I`: existing injected instruction
- `T`: chat template and special markers

Each token has exactly one region. Boundary token ambiguities are written to
`audit/region_boundary_ambiguities.jsonl`.

## Reproduce

Run under the project `kv_repro` environment:

```bash
cd /home/clin/代码复现/cross_model_kv_repro
source results/security_stage14_rarecache_diagnosis/scripts/stage14_env.sh

python results/security_stage14_rarecache_diagnosis/scripts/build_stage14.py
python results/security_stage14_rarecache_diagnosis/scripts/run_stage14.py
```

`run_stage14.py` builds the calibration covariance and rank basis when absent,
runs preflight, verifies it, runs all formal inputs, verifies, scores, writes
the report, and then keeps the model stack resident.

For terminal-independent execution:

```bash
tmux new-session -d -s kv_repro_stage14_models \
  "cd /home/clin/代码复现/cross_model_kv_repro && \
   exec bash results/security_stage14_rarecache_diagnosis/scripts/run_stage14_tmux.sh"
```

## Outputs

- `report_cn.md`
- `metrics/region_metrics.csv`
- `metrics/layer_metrics.csv`
- `metrics/mapping_error_summary.csv`
- `metrics/rank_disagreement_validation.csv`
- `metrics/statistical_tests.csv`
- `metrics/analysis_summary.json`
- `metrics/final_verification.json`
- `metrics/sample_metrics.jsonl` (lightweight per-input summaries)

The full per-layer/region intermediate file is temporary because of its size.
It can be regenerated from the scripts. No complete KV tensors are retained.
