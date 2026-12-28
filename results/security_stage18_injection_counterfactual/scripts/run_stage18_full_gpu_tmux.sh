#!/usr/bin/env bash
set -euo pipefail

source /home/clin/代码复现/cross_model_kv_repro/results/security_stage18_injection_counterfactual/scripts/stage18_env.sh
export KV_REPRO_FULL_GPU=1
export KV_REPRO_PHYSICAL_GPU="${KV_REPRO_PHYSICAL_GPU:-1}"
export CUDA_VISIBLE_DEVICES="$KV_REPRO_PHYSICAL_GPU"

cd "$PROJECT_ROOT"
while true; do
  set +e
  /home/clin/.conda/envs/kv_repro/bin/python "$RESULT_ROOT/scripts/run_stage18.py" \
    2>&1 | tee -a /tmp/缓存/cross_model_kv_repro/stage18/run.log
  status=${PIPESTATUS[0]}
  set -e
  echo "Full-GPU worker exited with status ${status}; keeping session alive and retrying in 10 seconds"
  sleep 10
done
