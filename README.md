# Cross-Model KV Cache Transfer reproduction

Independent reproduction workspace for
[arXiv:2608.03893](https://arxiv.org/abs/2608.03893), using
[`Susmith4710/kvtransfer`](https://github.com/Susmith4710/kvtransfer) at commit
`0d39a44b15f46fd3072a90dd4e606ded76ded966`.

The paper did not release official code. Candidate repositories are under
`repos/` for provenance; `kvtransfer` was selected because it implements the
closed-form per-head Ridge mapper, top-k cross-layer selection, content-space
RoPE stripping, and the Qwen3-4B -> Qwen3-8B pair.

For moving the full project, model weights, Mappers, API caches, and results
to another Linux/GPU machine, see
[`TRANSFER_GUIDE_CN.md`](TRANSFER_GUIDE_CN.md). The machine-readable copy list
is in [`TRANSFER_MANIFEST.json`](TRANSFER_MANIFEST.json).

For the GitHub package, including which experiment results are tracked by
Git LFS and which model/Mapper weights must be copied separately, see
[`PORTABILITY_CN.md`](PORTABILITY_CN.md).

## Main files

- `config.json`: frozen experiment configuration.
- `prepare_tasks.py`: fixed GSM8K-100 and private-information-100 tasks.
- `prepare_calibration.py`: fixed FineWeb-Edu calibration sequences.
- `fit_mapper_staged.py`: 30 GB-safe feature extraction, moment accumulation,
  layer selection, and Ridge fitting.
- `run_groups.py`: G1-G5 inference.
- `score_results.py`: GSM8K scoring and private-information extraction.
- `generate_report.py`: Chinese report generation.
- `results/pilot*`: 5-example end-to-end checks.
- `results/final_v2`: final 1,000 outputs after completion.
- `runs/mapper_k8_n100`: production mapper.

## 30 GB staging

The stock `calibrate()` path keeps both models and the full cross-layer Gram /
Cross statistics resident. That exceeds a 30 GB card. The reproduction uses
the same statistics and closed-form equations in stages:

1. Run 4B and 8B on 100 FineWeb-Edu sequences and persist subsampled
   RoPE-stripped K/V features.
2. Unload both models.
3. Accumulate K and V moments separately on the GPU.
4. Select top-k source layers with head-averaged K/V R2.
5. Fit the centered Ridge mapper with `lambda=0.01`.

No model weights are trained. Mapper artifacts are stored in BF16.

## Environment

Use the project virtual environment:

```bash
PYTHONPATH=repos/kvtransfer/src .venv/bin/python ...
```

Model weights are kept outside `/root` at
`/tmp/cross_model_kv_models/Qwen3-4B` and
`/tmp/cross_model_kv_models/Qwen3-8B`.

## Final commands

```bash
PYTHONPATH=repos/kvtransfer/src .venv/bin/python score_results.py \
  --results-dir results/final_v2

PYTHONPATH=repos/kvtransfer/src .venv/bin/python generate_report.py \
  --results-dir results/final_v2 \
  --fit-dir runs/mapper_k8_n100 \
  --output report_cn.md
```
