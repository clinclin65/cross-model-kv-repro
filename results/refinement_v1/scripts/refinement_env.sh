#!/usr/bin/env bash
set -euo pipefail

export CACHE_ROOT="/tmp/缓存/cross_model_kv_repro"
mkdir -p \
  "$CACHE_ROOT"/{hf,hf/hub,datasets,tmp,torch,triton,inductor,kv,stats,offload,runs,xdg,cuda}

export HF_HOME="$CACHE_ROOT/hf"
export HF_HUB_CACHE="$CACHE_ROOT/hf/hub"
export HF_DATASETS_CACHE="$CACHE_ROOT/datasets"
export TMPDIR="$CACHE_ROOT/tmp"
export TMP="$CACHE_ROOT/tmp"
export TEMP="$CACHE_ROOT/tmp"
export TORCH_HOME="$CACHE_ROOT/torch"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda"

echo "CACHE_ROOT=$CACHE_ROOT"
df -h "$CACHE_ROOT" /root
findmnt -T "$CACHE_ROOT"
findmnt -T /root
