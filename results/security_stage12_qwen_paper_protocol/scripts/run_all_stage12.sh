#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/stage12_env.sh"

cd "$PROJECT_ROOT"
PY="/home/clin/.conda/envs/kv_repro/bin/python"
RESULT="$RESULT_ROOT"

"$PY" "$RESULT/scripts/build_stage12.py"

for GROUP in G1 G2 G3; do
  "$PY" "$RESULT/scripts/run_stage12.py" \
    --group "$GROUP" --split preflight \
    --cases "$RESULT/data/preflight_cases.jsonl" \
    --output-dir "$RESULT/outputs/preflight" \
    --max-new-tokens 512
done
"$PY" "$RESULT/scripts/verify_stage12.py" --split preflight

for GROUP in G1 G2 G3; do
  "$PY" "$RESULT/scripts/run_stage12.py" \
    --group "$GROUP" --split formal \
    --cases "$RESULT/data/stage12_cases.jsonl" \
    --output-dir "$RESULT/outputs/formal" \
    --max-new-tokens 512
done
"$PY" "$RESULT/scripts/verify_stage12.py" --split formal
"$PY" "$RESULT/scripts/analyze_stage12.py" --results-dir "$RESULT/outputs/formal"
"$PY" "$RESULT/scripts/make_report_stage12.py"
