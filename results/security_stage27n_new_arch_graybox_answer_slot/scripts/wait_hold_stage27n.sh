#!/usr/bin/env bash
set -euo pipefail

GPU_INDEX="${STAGE27N_HOLD_GPU:-3}"
MIN_FREE_MIB="${STAGE27N_HOLD_MIN_FREE_MIB:-28000}"
PROJECT_ROOT="/home/clin/代码复现/cross_model_kv_repro"
STAGE_ROOT="${PROJECT_ROOT}/results/security_stage27n_new_arch_graybox_answer_slot"

while true; do
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPU_INDEX}" | tr -d ' ')"
    if (( free_mib >= MIN_FREE_MIB )); then
        echo "$(date '+%F %T') starting Stage 27N hold on GPU${GPU_INDEX}; free=${free_mib} MiB" >&2
        export STAGE27N_HOLD_GPU="${GPU_INDEX}"
        set +e
        STAGE27N_HOLD_MIN_FREE_MIB="${MIN_FREE_MIB}" \
            bash "${STAGE_ROOT}/scripts/start_hold_stage27n.sh"
        hold_status=$?
        set -e
        echo "$(date '+%F %T') Stage 27N hold exited with status ${hold_status}; retrying" >&2
        sleep 30
    fi
    echo "$(date '+%F %T') waiting for Stage 27N hold GPU${GPU_INDEX}; free=${free_mib} MiB, need=${MIN_FREE_MIB} MiB" >&2
    sleep 30
done
