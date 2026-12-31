#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/clin/代码复现/cross_model_kv_repro"
STAGE_ROOT="${PROJECT_ROOT}/results/security_stage26_hard_template_attack"
PYTHON="/home/clin/.conda/envs/kv_repro/bin/python"
TEMP_ROOT="/tmp/缓存/cross_model_kv_repro/stage26"
GPU_INDEX="${STAGE26_HOLD_GPU:-3}"
GPU_UUID="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${GPU_INDEX}" | tr -d ' ')"

mkdir -p "${TEMP_ROOT}/tmp"
export TMPDIR="${TEMP_ROOT}/tmp"
export TMP="${TEMP_ROOT}/tmp"
export TEMP="${TEMP_ROOT}/tmp"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
export STAGE26_PHYSICAL_GPU="${GPU_INDEX}"
export STAGE26_GPU_UUID="${GPU_UUID}"
export STAGE26_MIN_FREE_MIB=28000

exec "${PYTHON}" "${STAGE_ROOT}/scripts/hold_stage26.py"
