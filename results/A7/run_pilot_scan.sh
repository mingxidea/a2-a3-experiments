#!/usr/bin/env bash
# Resume the five rate-independent candidate evaluations after S0 passes.
set -euo pipefail
work=${A7_WORK:-/root/a7}
out="$work/stage1_pilot"
rx=/root/miniconda3/envs/app/bin/python
eval_py=/tmp/a5-nr-env/bin/python
export PYTHONDONTWRITEBYTECODE=1
export VAA_CODE_ROOT=/root/cloud-storage/kodak-style-routes-20261127/full24_baseline
export CLIPCSD_ROOT="$work/clipcsd/root"
export A6_CLIPCSD_CLI="$work/inputs/reproduce/clipcsd/clip_csd_a6.py"
export A6_LPIPS_CLI="$work/inputs/reproduce/lpips/lpips_a6.py"
export A6_LPIPS_HUB="$work/models/hub"
export TORCH_HOME="$work/models"
reference=/root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference
mkdir -p "$out"
exec 9>"$out/scan.lock"
flock -n 9 || { echo 'A pilot scan already holds the lock'; exit 1; }
# pilot.py validates that this receipt is bound to the actual 60-row S0 manifest.
test -s "$out/s0_equivalence.json"
tables=("$out/S0_baseline/scores.csv")
for scheme in S1_early_content_ramp S2_early_neutral_prompt S3_heavy_early_anchor S4_front_loaded_sigmas S4b_dense_early_sigmas; do
    "$rx" -u "$work/receiver/pilot.py" --scheme "$scheme" --inputs "$work/inputs" --out "$out"
    scores="$out/$scheme/scores.csv"
    "$eval_py" -u "$work/evaluation/score.py" --manifest "$out/$scheme/manifest.csv" --image-root "$work" \
        --reference-root "$reference" --output "$scores" --evaluator "$work/inputs/evaluate_ultralow.py"
    tables+=("$scores")
done
"$eval_py" "$work/evaluation/pilot.py" gate --scores "${tables[@]}" \
    --equivalence "$out/s0_equivalence.json" --output "$out/stage1_gate_comparison.json"
