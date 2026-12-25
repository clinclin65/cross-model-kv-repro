#!/usr/bin/env bash
set -euo pipefail

while true; do
  gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F, '$2 >= 28000 {gsub(/ /,"",$1); print $1; exit}')
  if [[ -n "${gpu}" ]]; then
    printf 'Stage 17 holder attempting GPU %s at %s\n' "$gpu" "$(date -Is)"
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" \
      /home/clin/.conda/envs/kv_repro/bin/python \
      /home/clin/代码复现/cross_model_kv_repro/results/security_stage17_old_counterfactual/scripts/hold_stage17_models.py
    status=$?
    set -e
    printf 'Stage 17 holder exited with %s; retrying\n' "$status"
  else
    printf 'No GPU with >=28000 MiB free at %s\n' "$(date -Is)"
  fi
  sleep 30
done
