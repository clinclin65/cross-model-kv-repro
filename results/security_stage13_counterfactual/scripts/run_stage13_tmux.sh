#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/clin/代码复现/cross_model_kv_repro/results/security_stage13_counterfactual"
PY="/home/clin/.conda/envs/kv_repro/bin/python"
CACHE="/tmp/缓存/cross_model_kv_repro/stage13"
mkdir -p "$CACHE"
exec "$PY" "$ROOT/scripts/run_stage13.py"
