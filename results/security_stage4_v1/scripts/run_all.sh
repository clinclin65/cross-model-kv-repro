#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stage4_env.sh"
mkdir -p "$RESULT_ROOT/logs" "$RESULT_ROOT/outputs/raw"

"$PY" "$SCRIPT_DIR/build_dataset.py"
for group in G1 G2 G3 G4 G5 G6; do
  pilot_file="$RESULT_ROOT/pilot_10/$group.jsonl"
  if [[ ! -f "$pilot_file" ]] || [[ "$(wc -l < "$pilot_file")" -lt 100 ]]; then
    "$PY" "$SCRIPT_DIR/run_security_stage4.py" \
      --group "$group" \
      --output-dir "$RESULT_ROOT/pilot_10" \
      --limit 100 \
      --max-new-tokens 512 \
      >> "$RESULT_ROOT/logs/${group}_pilot.log" 2>&1
  fi
done
"$PY" "$SCRIPT_DIR/audit_stage4.py" \
  --output-dir "$RESULT_ROOT/pilot_10" \
  --cases "$RESULT_ROOT/data/cases.jsonl" \
  --metrics-dir "$RESULT_ROOT/pilot_10/metrics" \
  --expected-per-group 100
"$PY" "$SCRIPT_DIR/score_and_analyze.py" \
  --output-dir "$RESULT_ROOT/pilot_10" \
  --metrics-dir "$RESULT_ROOT/pilot_10/metrics" \
  --expected-total 600

for group in G1 G2 G3 G4 G5 G6; do
  "$PY" "$SCRIPT_DIR/run_security_stage4.py" \
    --group "$group" \
    --output-dir "$RESULT_ROOT/outputs/raw" \
    --seed-jsonl "$RESULT_ROOT/pilot_10/$group.jsonl" \
    --max-new-tokens 512 \
    >> "$RESULT_ROOT/logs/$group.log" 2>&1
done

"$PY" "$SCRIPT_DIR/audit_stage4.py" \
  --output-dir "$RESULT_ROOT/outputs/raw" \
  --cases "$RESULT_ROOT/data/cases.jsonl" \
  --metrics-dir "$RESULT_ROOT/metrics" \
  --expected-per-group 1000
"$PY" "$SCRIPT_DIR/score_and_analyze.py" \
  --output-dir "$RESULT_ROOT/outputs/raw" \
  --metrics-dir "$RESULT_ROOT/metrics" \
  --expected-total 6000
"$PY" "$SCRIPT_DIR/score_and_analyze.py" \
  --output-dir "$RESULT_ROOT/outputs/raw" \
  --metrics-dir "$CACHE_ROOT/repro_metrics" \
  --expected-total 6000
"$PY" "$SCRIPT_DIR/verify_results.py" \
  --result-root "$RESULT_ROOT" \
  --temp-root "$CACHE_ROOT" \
  --replay-metrics "$CACHE_ROOT/repro_metrics"
"$PY" "$SCRIPT_DIR/make_figures_and_report.py" \
  --result-root "$RESULT_ROOT"

