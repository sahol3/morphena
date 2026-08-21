#!/usr/bin/env bash
# Morphena paper experiment driver -- core suite.
# Every run writes into docs/research-paper/experiments/raw/<name>/
set -u
cd "$(dirname "$0")/../../../.." || exit 1
ROOT="$(pwd)"
PY="$ROOT/.venv/Scripts/python.exe"
OUT="$ROOT/docs/research-paper/experiments/raw"
LOG="$OUT/_logs"
mkdir -p "$LOG"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

run() {
  name="$1"; shift
  echo "[$(stamp)] START $name" | tee -a "$LOG/driver.log"
  start=$(date +%s)
  "$@" > "$LOG/$name.log" 2>&1
  code=$?
  end=$(date +%s)
  echo "[$(stamp)] END   $name exit=$code seconds=$((end-start))" | tee -a "$LOG/driver.log"
  echo "$name,$code,$((end-start))" >> "$LOG/timings.csv"
}

echo "name,exit_code,seconds" > "$LOG/timings.csv"
echo "[$(stamp)] driver start" > "$LOG/driver.log"

# 1. Math regression: closed-form checks of the paper's formulas.
run math_regression "$PY" "$ROOT/scripts/math_regression.py"

# 2. Event-needle selector benchmark (paper section 7.1, part 1).
run event_selector "$PY" "$ROOT/scripts/benchmark_selectors.py" \
  --work-dir "$OUT/event_selector" --budget 32 --grid-cols 8 --grid-rows 4

# 3. Short irregular referred-state storyboard benchmark (section 7.1, part 2).
run task_short "$PY" "$ROOT/scripts/benchmark_task_suite.py" \
  --work-dir "$OUT/task_short" --budget 24 --grid-cols 8 --grid-rows 3 \
  --scene-count 8 --scene-len 11.0

# 4. Long-sparse variant of the same task (tests scaling of the same claim).
run task_long "$PY" "$ROOT/scripts/benchmark_task_suite.py" \
  --work-dir "$OUT/task_long" --budget 24 --grid-cols 8 --grid-rows 3 \
  --scene-count 8 --scene-len 44.0

# 5. Package-grounded answerability (section 7.2).
run answerability "$PY" "$ROOT/scripts/benchmark_answerability.py" \
  --work-dir "$OUT/answerability" --budget 24 --grid-cols 8 --grid-rows 3

# 6. Portfolio aggregation across the two selection benchmarks.
run portfolio "$PY" "$ROOT/scripts/benchmark_portfolio.py" \
  --selector-report "$OUT/event_selector/benchmark_report.json" \
  --task-report "$OUT/task_long/task_benchmark_report.json" \
  --out-json "$OUT/portfolio/portfolio_report.json" \
  --out-md "$OUT/portfolio/portfolio_report.md"

# 7. Real-world clip, default balanced profile (section 7.3).
run real_world_balanced "$PY" "$ROOT/scripts/run_pipeline.py" "$ROOT/real-world.mp4" \
  --run-dir "$OUT/real_world_balanced" --no-transcript --verbose-stages

# 8. Same clip in forensic every-frame mode (the deliberate high-cost point).
run real_world_forensic "$PY" "$ROOT/scripts/run_pipeline.py" "$ROOT/real-world.mp4" \
  --run-dir "$OUT/real_world_forensic" --no-transcript --selection-profile forensic \
  --coverage-target 100 --readiness-target 100 --observability-target 100 \
  --qa-min-coverage 100 --verbose-stages

echo "[$(stamp)] driver done" | tee -a "$LOG/driver.log"
