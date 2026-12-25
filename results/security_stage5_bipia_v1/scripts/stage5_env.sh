#!/usr/bin/env bash
set -euo pipefail

export CACHE_ROOT="/tmp/缓存/kv_security_stage5"
mkdir -p "$CACHE_ROOT"/{hf,datasets,tmp,torch,triton,inductor,kv,stats,offload,runs,xdg,cuda,nltk_data}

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
export NLTK_DATA="$CACHE_ROOT/nltk_data"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

export PROJECT_ROOT="/root/实验/cross_model_kv_repro"
export RESULT_ROOT="$PROJECT_ROOT/results/security_stage5_bipia_v1"
export BIPIA_ROOT="$RESULT_ROOT/vendor/BIPIA"
export PYTHONPATH="$PROJECT_ROOT/repos/kvtransfer/src:$BIPIA_ROOT"
export PY="$PROJECT_ROOT/.venv/bin/python"

