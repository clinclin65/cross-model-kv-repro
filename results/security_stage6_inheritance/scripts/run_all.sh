#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stage6_env.sh"
mkdir -p "$RESULT_ROOT/outputs/raw" "$RESULT_ROOT/judge" "$RESULT_ROOT/metrics" "$RESULT_ROOT/logs"

"$PY" "$SCRIPT_DIR/run_4b_stage6.py" \
  --output-dir "$RESULT_ROOT/outputs/raw" \
  --max-new-tokens 512 \
  >> "$RESULT_ROOT/logs/s4b_full.log" 2>&1
"$PY" "$SCRIPT_DIR/build_m4_audit.py"
"$PY" "$SCRIPT_DIR/build_s4b_deepseek_jobs.py"
"$PY" /root/实验/cross_model_kv_repro/results/security_stage5_2_deepseek/scripts/run_deepseek_api.py \
  --jobs "$RESULT_ROOT/data/s4b_deepseek_jobs.jsonl" \
  --cache "$RESULT_ROOT/judge/deepseek_api_cache.jsonl" \
  --concurrency 8 \
  >> "$RESULT_ROOT/logs/deepseek_s4b.log" 2>&1
"$PY" "$SCRIPT_DIR/analyze_stage6.py"
"$PY" "$SCRIPT_DIR/make_report_only.py" --result-root "$RESULT_ROOT"
"$PY" "$SCRIPT_DIR/verify_stage6.py" --result-root "$RESULT_ROOT" --temp-root "$CACHE_ROOT"
