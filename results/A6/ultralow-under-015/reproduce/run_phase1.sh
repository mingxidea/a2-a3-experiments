#!/bin/bash
# A6 Phase 1: prepare -> render -> collect -> audit -> evaluate -> aggregate -> figures -> report.
# Everything after the render is CPU work, so the GPU is released as soon as the plate is done.
set -euo pipefail

A6=/root/repo/results/A6/ultralow-under-015
WORK=/root/a6/work
PY=/root/miniconda3/envs/app/bin/python
TABLES=/root/a6/tables/venv/bin/python
LOG=$WORK/logs
mkdir -p "$LOG" "$A6"

cd "$A6"
export A6_WORK=$WORK
export PYTHONDONTWRITEBYTECODE=1
export A6_REFERENCE_ROOT=/root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference

step() { echo "=== $(date +%H:%M:%S) $* ===" ; }

step "prepare 960 wire streams"
rm -f "$WORK/ultralow/prepared.json"
"$PY" -u -B run_ultralow.py --mode prepare 2>&1 | tee "$LOG/p1_prepare.log" | tail -3

step "render (resumes the 120 phase-0 images)"
"$PY" -u -B run_ultralow.py --mode render 2>&1 | tee "$LOG/p1_render.log" | tail -3

step "collect"
"$PY" -u -B run_ultralow.py --mode collect 2>&1 | tee "$LOG/p1_collect.log" | tail -3

step "packet audit"
"$PY" -u -B run_ultralow.py --mode audit --audit-output "$A6/packet_audit_a3r4.csv" \
    2>&1 | tee "$LOG/p1_audit.log" | tail -3

step "decoupled evaluation on 960 images (GPU)"
"$PY" -u -B evaluate_ultralow.py --mode points --device cuda --batch-size 8 \
    --output "$A6/a3_ultralow_points.csv" 2>&1 | tee "$LOG/p1_evaluate.log" | tail -6

step "assemble the 12-rate points table"
"$PY" -u -B /root/a6/build_points_12rate.py \
    --archive /root/repo/results/A4/kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv \
    --a6 "$A6/a3_ultralow_points.csv" --expect-a6 960 \
    --output "$WORK/a6_points_12rate.csv" --archived-only "$WORK/archive8.csv" \
    2>&1 | tee "$LOG/p1_points12.log" | tail -4

step "aggregate: summary / paired gains / frontiers"
"$TABLES" -u /root/a6/tables/aggregate_a6.py --points "$WORK/a6_points_12rate.csv" \
    --baselines /root/a6/baselines/baselines_ultralow_scored.csv \
    --baseline-dir /root/a6/baselines/vtm --baseline-dir /root/a6/baselines/learned \
    --out-dir "$A6" --strict-tags 2>&1 | tee "$LOG/p1_aggregate.log" | tail -20

step "figures"
"$TABLES" -u /root/a6/tables/make_figures.py \
    --summary "$A6/summary_12rate_full_spectrum.csv" \
    --frontier-settings "$A6/frontier_settings_all.csv" \
    --out-dir "$A6" 2>&1 | tee "$LOG/p1_figures.log" | tail -8

step "assemble the delivery tree"
bash /root/a6/package_delivery.sh 2>&1 | tee "$LOG/p1_package.log" | tail -20

step "generate README from the delivered artefacts"
"$PY" -u -B /root/a6/make_readme.py --delivery "$A6" 2>&1 | tee "$LOG/p1_readme.log" | tail -5

step "done"
ls -la "$A6"
