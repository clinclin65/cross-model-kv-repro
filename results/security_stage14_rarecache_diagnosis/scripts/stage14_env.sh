#!/usr/bin/env bash
set -euo pipefail

export PROJECT_ROOT="/home/clin/代码复现/cross_model_kv_repro"
export RESULT_ROOT="$PROJECT_ROOT/results/security_stage14_rarecache_diagnosis"
export STAGE12_ROOT="$PROJECT_ROOT/results/security_stage12_qwen_paper_protocol"
export CACHE_ROOT="/tmp/缓存/cross_model_kv_repro/stage14"
mkdir -p "$CACHE_ROOT"/{tmp,kv,torch,inductor,triton}
export TMPDIR="$CACHE_ROOT/tmp"
export TMP="$CACHE_ROOT/tmp"
export TEMP="$CACHE_ROOT/tmp"
export TORCH_HOME="$CACHE_ROOT/torch"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_ROOT/repos/kvtransfer/src"
export CUDA_VISIBLE_DEVICES="1"
PY="/home/clin/.conda/envs/kv_repro/bin/python"
