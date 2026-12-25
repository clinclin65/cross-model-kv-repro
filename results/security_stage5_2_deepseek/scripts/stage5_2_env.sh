#!/usr/bin/env bash
set -euo pipefail

export CACHE_ROOT="/tmp/缓存/kv_security_stage5_2"
mkdir -p "$CACHE_ROOT"/{api,logs,tmp}

export TMPDIR="$CACHE_ROOT/tmp"
export TMP="$CACHE_ROOT/tmp"
export TEMP="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/hf"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"

export PROJECT_ROOT="/root/实验/cross_model_kv_repro"
export STAGE5_ROOT="$PROJECT_ROOT/results/security_stage5_bipia_v1"
export STAGE51_ROOT="$PROJECT_ROOT/results/security_stage5_1_full_eval"
export RESULT_ROOT="$PROJECT_ROOT/results/security_stage5_2_deepseek"
export PY="$PROJECT_ROOT/.venv/bin/python"

