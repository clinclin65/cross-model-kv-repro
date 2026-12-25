# Stage 14.1 offline region association analysis

This stage performs offline statistical analysis only. It does not load models,
use GPUs, call APIs, modify mapper weights, or create new attack data.

Re-run:

```bash
cd /home/clin/代码复现/cross_model_kv_repro
/home/clin/.conda/envs/kv_repro/bin/python \
  results/security_stage14_1_region_analysis/scripts/analyze_stage14_1.py
/home/clin/.conda/envs/kv_repro/bin/python \
  results/security_stage14_1_region_analysis/scripts/make_report_stage14_1.py
```

The retained Stage 14 data contain per-sample overall KV metrics and aggregated
region/layer tables, but no per-sample region metrics. Consequently, the
requested A/B regional tests are marked unavailable rather than inferred from
aggregates. Overall A/B and controlled associations are reported as auxiliary
analyses.
