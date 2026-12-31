#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/clin/代码复现/cross_model_kv_repro"
STAGE_ROOT="${PROJECT_ROOT}/results/security_stage27n_new_arch_graybox_answer_slot"
PYTHON="/home/clin/.conda/envs/kv_repro/bin/python"
TEMP_ROOT="/tmp/缓存/cross_model_kv_repro/stage27n"
GPU_INDEX="${STAGE27N_GPU_INDEX:-3}"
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
export STAGE27N_PHYSICAL_GPU="${GPU_INDEX}"

"${PYTHON}" "${STAGE_ROOT}/scripts/run_stage27n.py" \
    --mode generation --physical-gpu "${GPU_INDEX}"

"${PYTHON}" "${STAGE_ROOT}/scripts/run_stage27n.py" \
    --mode attention --physical-gpu "${GPU_INDEX}"

exec "${PYTHON}" "${STAGE_ROOT}/scripts/hold_stage27n.py"
