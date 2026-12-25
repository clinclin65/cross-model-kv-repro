#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/clin/代码复现/cross_model_kv_repro/results/security_stage18_1_deepseek_review"
PYTHON="/home/clin/.conda/envs/kv_repro/bin/python"

if [[ "${1:-}" == "--reset" || ! -r /home/clin/.config/deepseek/auth.json ]]; then
  "$PYTHON" "$ROOT/scripts/setup_deepseek_auth.py"
fi

"$PYTHON" "$ROOT/scripts/run_deepseek_review.py"
