#!/usr/bin/env bash
set -u

ROOT="/home/clin/代码复现/cross_model_kv_repro/results/security_stage26_hard_template_attack"
FINAL="${ROOT}/final_verification.json"
PYTHON="/home/clin/.conda/envs/kv_repro/bin/python"

while true; do
    if [ -f "${FINAL}" ]; then
        echo "FINAL_VERIFICATION_DONE $(date '+%Y-%m-%d %H:%M:%S')"
        "${PYTHON}" "${ROOT}/scripts/analyze_stage26.py"
        echo "ANALYSIS_EXIT_CODE $?"
        break
    fi
    sleep 30
done
