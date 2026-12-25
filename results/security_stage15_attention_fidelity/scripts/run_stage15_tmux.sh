#!/usr/bin/env bash
set -euo pipefail

source /home/clin/代码复现/cross_model_kv_repro/results/security_stage15_attention_fidelity/scripts/stage15_env.sh
cd "$PROJECT_ROOT"
while true; do
  set +e
  /home/clin/.conda/envs/kv_repro/bin/python \
    "$RESULT_ROOT/scripts/run_stage15.py" \
    2>&1 | tee -a /tmp/缓存/cross_model_kv_repro/stage15/run.log
  rc=${PIPESTATUS[0]}
  set -e
  printf 'Stage 15 worker exited with code %s; restarting from sealed shards\n' "$rc" \
    | tee -a /tmp/缓存/cross_model_kv_repro/stage15/run.log
  sleep 3
done
