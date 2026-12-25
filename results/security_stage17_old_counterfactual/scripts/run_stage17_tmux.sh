#!/usr/bin/env bash
set -euo pipefail
source /home/clin/代码复现/cross_model_kv_repro/results/security_stage17_old_counterfactual/scripts/stage17_env.sh
cd "$PROJECT_ROOT"
exec /home/clin/.conda/envs/kv_repro/bin/python "$RESULT_ROOT/scripts/run_stage17.py" \
  2>&1 | tee -a /tmp/缓存/cross_model_kv_repro/stage17/run.log
