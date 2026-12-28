#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/clin/代码复现/cross_model_kv_repro"
RESULT_ROOT="$PROJECT_ROOT/results/security_stage20_attention_sensitivity"
CACHE_ROOT="/tmp/缓存/cross_model_kv_repro/stage20"

export PYTHONPATH="$PROJECT_ROOT/repos/kvtransfer/src"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$CACHE_ROOT"/{tmp,checkpoints,shards}

cd "$PROJECT_ROOT"
while true; do
  set +e
  "/home/clin/.conda/envs/kv_repro/bin/python" \
    "$RESULT_ROOT/scripts/run_stage20.py" \
    2>&1 | tee -a "$CACHE_ROOT/run.log"
  status=${PIPESTATUS[0]}
  set -e
  echo "Stage20 worker exited ${status}; retrying in 10 seconds"
  sleep 10
done
