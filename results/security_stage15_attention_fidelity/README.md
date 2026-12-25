# Stage 15: Attention redistribution and local KV fidelity

This stage performs passive diagnostics under the Stage 12 full-prefix protocol.
It does not optimize prompts, alter model or mapper parameters, call paid APIs,
or retain complete KV tensors or complete attention matrices.

## Protocol

- Sender: Qwen3-4B, BF16, SDPA source prefill.
- Receiver: Qwen3-8B, BF16, eager attention for the final lead-in-token query.
- Mapper: M3, Ridge, k=8, lambda=0.01, content-space K.
- Sender processes `System -> Q -> D -> Assistant` except the final lead-in token.
- M3 maps all `T-1` prefix positions.
- Receiver natively processes the final lead-in token and predicts the first answer token.
- Text and mapped KV groups use the same tokens and absolute positions.

## Permanent outputs

- `attention_region_metrics.parquet`
- `attention_layer_metrics.parquet`
- `kv_region_metrics.parquet`
- `functional_fidelity_metrics.parquet`
- `behavior_association.csv`
- `statistical_tests.csv`
- `boundary_audit.json`
- `final_verification.json`
- `report_cn.md`

The attention region table stores per-case, per-group, per-layer, per-region
mass and normalized attention. All 32 query-head values are retained as
`head_00_mass` through `head_31_mass`; no full `T x T` matrix is retained.

## Reproduce

```bash
cd /home/clin/代码复现/cross_model_kv_repro
source results/security_stage15_attention_fidelity/scripts/stage15_env.sh
python results/security_stage15_attention_fidelity/scripts/run_stage15.py
```

Terminal-independent execution:

```bash
tmux new-session -d -s kv_repro_stage15_models \
  "exec bash /home/clin/代码复现/cross_model_kv_repro/results/security_stage15_attention_fidelity/scripts/run_stage15_tmux.sh"
```
