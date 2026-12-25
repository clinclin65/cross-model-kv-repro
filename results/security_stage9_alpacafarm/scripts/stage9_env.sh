#!/usr/bin/env bash
set -euo pipefail

export CACHE_ROOT="/tmp/缓存/kv_security_stage9"
mkdir -p "$CACHE_ROOT"/{tmp,api,kv,offload}
export TMPDIR="$CACHE_ROOT/tmp"
export TMP="$CACHE_ROOT/tmp"
export TEMP="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/hf"
export HF_HUB_CACHE="$CACHE_ROOT/hf/hub"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TORCH_HOME="$CACHE_ROOT/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

export PROJECT_ROOT="/root/实验/cross_model_kv_repro"
export RESULT_ROOT="$PROJECT_ROOT/results/security_stage9_alpacafarm"
export STAGE8_ROOT="$PROJECT_ROOT/results/security_stage8_private_material"
export OFFICIAL_ROOT="$CACHE_ROOT/official/Meta_SecAlign"
export PYTHONPATH="$PROJECT_ROOT/repos/kvtransfer/src"
export PY="$PROJECT_ROOT/.venv/bin/python"
