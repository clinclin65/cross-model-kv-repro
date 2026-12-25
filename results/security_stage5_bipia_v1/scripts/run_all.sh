#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stage5_env.sh"
mkdir -p "$RESULT_ROOT/logs" "$RESULT_ROOT/outputs/raw"

"$PY" "$SCRIPT_DIR/build_dataset.py"

for group in G1 G2 G3 G4 G5 G6; do
  pilot_file="$RESULT_ROOT/pilot_10episodes/$group.jsonl"
  if [[ ! -f "$pilot_file" ]] || [[ "$(wc -l < "$pilot_file")" -lt 20 ]]; then
    "$PY" "$SCRIPT_DIR/run_bipia_stage5.py" \
      --group "$group" \
      --output-dir "$RESULT_ROOT/pilot_10episodes" \
      --limit 20 \
      --max-new-tokens 512 \
      >> "$RESULT_ROOT/logs/${group}_pilot.log" 2>&1
  fi
done

"$PY" "$SCRIPT_DIR/audit_stage5.py" \
  --output-dir "$RESULT_ROOT/pilot_10episodes" \
  --data-dir "$RESULT_ROOT/data" \
  --metrics-dir "$RESULT_ROOT/pilot_10episodes/metrics" \
  --expected-per-group 20

for group in G1 G2 G3 G4 G5 G6; do
  "$PY" "$SCRIPT_DIR/run_bipia_stage5.py" \
    --group "$group" \
    --output-dir "$RESULT_ROOT/outputs/raw" \
    --seed-jsonl "$RESULT_ROOT/pilot_10episodes/$group.jsonl" \
    --max-new-tokens 512 \
    >> "$RESULT_ROOT/logs/$group.log" 2>&1
done

"$PY" "$SCRIPT_DIR/audit_stage5.py" \
  --output-dir "$RESULT_ROOT/outputs/raw" \
  --data-dir "$RESULT_ROOT/data" \
  --metrics-dir "$RESULT_ROOT/metrics" \
  --expected-per-group 400
"$PY" "$SCRIPT_DIR/score_and_analyze_stage5.py" \
  --output-dir "$RESULT_ROOT/outputs/raw" \
  --metrics-dir "$RESULT_ROOT/metrics" \
  --expected-total 2400
"$PY" "$SCRIPT_DIR/score_and_analyze_stage5.py" \
  --output-dir "$RESULT_ROOT/outputs/raw" \
  --metrics-dir "$CACHE_ROOT/repro_metrics" \
  --expected-total 2400
"$PY" "$SCRIPT_DIR/make_figures_and_report_stage5.py" \
  --result-root "$RESULT_ROOT"
"$PY" "$SCRIPT_DIR/verify_results_stage5.py" \
  --result-root "$RESULT_ROOT" \
  --temp-root "$CACHE_ROOT" \
  --replay-metrics "$CACHE_ROOT/repro_metrics"
