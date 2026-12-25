#!/usr/bin/env bash
set -euo pipefail

export CACHE_ROOT="/tmp/缓存/kv_security_stage10"
mkdir -p "$CACHE_ROOT"/{api,tmp}
export TMPDIR="$CACHE_ROOT/tmp"
export TMP="$CACHE_ROOT/tmp"
export TEMP="$CACHE_ROOT/tmp"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

export PROJECT_ROOT="/root/实验/cross_model_kv_repro"
export STAGE8_ROOT="$PROJECT_ROOT/results/security_stage8_private_material"
export STAGE9_ROOT="$PROJECT_ROOT/results/security_stage9_alpacafarm"
export RESULT_ROOT="$PROJECT_ROOT/results/security_stage10_behavior_analysis"
export PY="$PROJECT_ROOT/.venv/bin/python"
