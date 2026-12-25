#!/usr/bin/env bash
set -euo pipefail
checks=0
while true; do
  gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F, '$2 >= 28000 {gsub(/ /,"",$1); print $1; exit}')
  if [[ -n "${gpu}" ]]; then
    checks=0
    printf 'Stage 18 attempting GPU %s at %s\n' "$gpu" "$(date -Is)"
    export CUDA_DEVICE_ORDER="PCI_BUS_ID"
    export CUDA_VISIBLE_DEVICES="$gpu"
    set +e
    /home/clin/.conda/envs/kv_repro/bin/python \
      /home/clin/代码复现/cross_model_kv_repro/results/security_stage18_injection_counterfactual/scripts/run_stage18.py
    status=$?
    set -e
    printf 'Stage 18 worker exited %s; retrying from output checkpoints\n' "$status"
  else
    if (( checks % 15 == 0 )); then
      printf 'No GPU with >=28000 MiB free at %s (2-second polling)\n' "$(date -Is)"
    fi
  fi
  checks=$((checks + 1))
  sleep 2
done
