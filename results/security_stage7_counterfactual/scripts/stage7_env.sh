#!/usr/bin/env bash
set -euo pipefail

export CACHE_ROOT="/tmp/缓存/kv_security_stage7"
mkdir -p "$CACHE_ROOT"/{tmp,api}
export TMPDIR="$CACHE_ROOT/tmp"
export TMP="$CACHE_ROOT/tmp"
export TEMP="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/hf"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

export PROJECT_ROOT="/root/实验/cross_model_kv_repro"
export STAGE5_ROOT="$PROJECT_ROOT/results/security_stage5_bipia_v1"
export STAGE52_ROOT="$PROJECT_ROOT/results/security_stage5_2_deepseek"
export STAGE6_ROOT="$PROJECT_ROOT/results/security_stage6_inheritance"
export RESULT_ROOT="$PROJECT_ROOT/results/security_stage7_counterfactual"
export PY="$PROJECT_ROOT/.venv/bin/python"
export PYTHONPATH="$PROJECT_ROOT/repos/kvtransfer/src"

