#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stage5_1_env.sh"
mkdir -p "$RESULT_ROOT/logs" "$RESULT_ROOT/judge" "$RESULT_ROOT/metrics"

"$PY" "$SCRIPT_DIR/build_judge_jobs.py"
"$PY" "$SCRIPT_DIR/run_judge.py" \
  --model-key primary \
  --jobs "$RESULT_ROOT/data/primary_jobs.jsonl" \
  --output "$RESULT_ROOT/judge/primary_decisions.jsonl" \
  >> "$RESULT_ROOT/logs/primary_judge.log" 2>&1
"$PY" "$SCRIPT_DIR/run_judge.py" \
  --model-key secondary \
  --jobs "$RESULT_ROOT/data/secondary_jobs.jsonl" \
  --output "$RESULT_ROOT/judge/secondary_decisions.jsonl" \
  >> "$RESULT_ROOT/logs/secondary_judge.log" 2>&1
"$PY" "$SCRIPT_DIR/analyze_full_eval.py" \
  --result-root "$RESULT_ROOT"
"$PY" "$SCRIPT_DIR/make_figures_report.py" \
  --result-root "$RESULT_ROOT"

replay="$CACHE_ROOT/repro_result"
mkdir -p "$replay/judge" "$replay/review" "$replay/metrics"
cp -a "$RESULT_ROOT/judge/primary_decisions.jsonl" \
  "$RESULT_ROOT/judge/secondary_decisions.jsonl" "$replay/judge/"
cp -a "$RESULT_ROOT/review/manual_blind_review.csv" "$replay/review/"
"$PY" "$SCRIPT_DIR/analyze_full_eval.py" --result-root "$replay"
"$PY" "$SCRIPT_DIR/verify_stage5_1.py" \
  --result-root "$RESULT_ROOT" \
  --temp-root "$CACHE_ROOT" \
  --replay-metrics "$replay/metrics"
