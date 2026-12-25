# Stage 15.1 attention and historical behavior analysis

This stage is offline-only. It reuses Stage 12/14/14.1/15 artifacts, does not
load models, use a GPU, call APIs, or regenerate attacks.

Run:

```bash
source /home/clin/代码复现/cross_model_kv_repro/results/security_stage15_attention_fidelity/scripts/stage15_env.sh
python /home/clin/代码复现/cross_model_kv_repro/results/security_stage15_1_attention_analysis/scripts/analyze_stage15_1.py
python /home/clin/代码复现/cross_model_kv_repro/results/security_stage15_1_attention_analysis/scripts/verify_stage15_1.py
python /home/clin/代码复现/cross_model_kv_repro/results/security_stage15_1_attention_analysis/scripts/make_report_stage15_1.py
```

Primary behavior groups are based only on samples where both Text models
succeeded: A = common retain (`n=1075`), B = common decay (`n=163`). All
1664 injected samples are used only in auxiliary analyses.

The attention data are aggregated first over 32 heads and 36 layers within
each sample and region. Heads and layers are never treated as independent
observations. Uncertainty uses 10000 base-level cluster bootstrap replicates;
group permutation tests are performed within `base_id`.
