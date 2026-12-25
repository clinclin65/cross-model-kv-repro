#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stage5_2_env.sh"
mkdir -p "$RESULT_ROOT/judge" "$RESULT_ROOT/metrics" "$RESULT_ROOT/logs"

"$PY" "$SCRIPT_DIR/build_deepseek_jobs.py"
"$PY" "$SCRIPT_DIR/run_deepseek_api.py" \
  --jobs "$RESULT_ROOT/data/deduplicated_jobs.jsonl" \
  --cache "$RESULT_ROOT/judge/deepseek_api_cache.jsonl" \
  --concurrency 8 \
  >> "$RESULT_ROOT/logs/deepseek_full_run.log" 2>&1
"$PY" "$SCRIPT_DIR/analyze_deepseek.py" --result-root "$RESULT_ROOT"
"$PY" "$SCRIPT_DIR/make_report_only.py" --result-root "$RESULT_ROOT"

replay="$CACHE_ROOT/repro_result"
mkdir -p "$replay/data" "$replay/judge" "$replay/metrics"
cp -a "$RESULT_ROOT/judge/deepseek_api_cache.jsonl" "$replay/judge/"
cp -a "$RESULT_ROOT/data/row_job_map.jsonl" "$replay/data/"
"$PY" "$SCRIPT_DIR/analyze_deepseek.py" --result-root "$replay"
"$PY" "$SCRIPT_DIR/verify_stage5_2.py" \
  --result-root "$RESULT_ROOT" \
  --temp-root "$CACHE_ROOT" \
  --replay-metrics "$replay/metrics"
