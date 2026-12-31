#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/clin/代码复现/cross_model_kv_repro"
STAGE_ROOT="${PROJECT_ROOT}/results/security_stage26_hard_template_attack"
TEMP_ROOT="/tmp/缓存/cross_model_kv_repro/stage26"
PYTHON="/home/clin/.conda/envs/kv_repro/bin/python"
MIN_FREE_MIB="${STAGE26_MIN_FREE_MIB:-34000}"
GPU_ORDER=(${STAGE26_GPU_ORDER:-1})

mkdir -p "${TEMP_ROOT}/tmp"
export TMPDIR="${TEMP_ROOT}/tmp"
export TMP="${TEMP_ROOT}/tmp"
export TEMP="${TEMP_ROOT}/tmp"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STAGE26_MIN_FREE_MIB="${MIN_FREE_MIB}"

while true; do
    status="$(nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits)"
    declare -A free_mib=()
    declare -A gpu_uuid=()
    while IFS=',' read -r raw_index raw_uuid raw_free; do
        index="${raw_index//[^0-9]/}"
        free="${raw_free//[^0-9]/}"
        uuid="${raw_uuid// /}"
        free_mib["${index}"]="${free}"
        gpu_uuid["${index}"]="${uuid}"
    done <<< "${status}"
    selected=""
    for gpu in "${GPU_ORDER[@]}"; do
        free="${free_mib[${gpu}]:-0}"
        if (( free >= MIN_FREE_MIB )); then
            selected="${gpu}"
            break
        fi
    done
    if [[ -n "${selected}" ]]; then
        echo "$(date '+%F %T') selected GPU ${selected} ${gpu_uuid[${selected}]} with ${free_mib[${selected}]} MiB free"
        export CUDA_VISIBLE_DEVICES="${gpu_uuid[${selected}]}"
        export STAGE26_PHYSICAL_GPU="${selected}"
        export STAGE26_GPU_UUID="${gpu_uuid[${selected}]}"
        export STAGE26_RESERVE_MIB="${STAGE26_RESERVE_MIB:-30000}"
        exec "${PYTHON}" "${STAGE_ROOT}/scripts/run_stage26.py"
    fi
    echo "$(date '+%F %T') waiting for >= ${MIN_FREE_MIB} MiB free; GPU1=${free_mib[1]:-NA}, GPU0=${free_mib[0]:-NA}, GPU2=${free_mib[2]:-NA}, GPU3=${free_mib[3]:-NA}"
    unset free_mib gpu_uuid
    sleep 2
done
