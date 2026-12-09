#!/usr/bin/env bash
# Continue from the completed Stage 1 gate, retaining the chosen schedule across rates.
set -euo pipefail
cd /root/a7
export PYTHONDONTWRITEBYTECODE=1
export VAA_CODE_ROOT=/root/cloud-storage/kodak-style-routes-20261127/full24_baseline
export CLIPCSD_ROOT=/root/a7/clipcsd/root
export A6_CLIPCSD_CLI=/root/a7/inputs/reproduce/clipcsd/clip_csd_a6.py
export A6_LPIPS_CLI=/root/a7/inputs/reproduce/lpips/lpips_a6.py
export A6_LPIPS_HUB=/root/a7/models/hub TORCH_HOME=/root/a7/models
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
rx=/root/miniconda3/envs/app/bin/python
eval_py=/tmp/a5-nr-env/bin/python
exec 9>after_pilot.lock
flock -n 9
gate=stage1_pilot/stage1_gate_comparison.json
read_field() {
    "$rx" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}
if [[ $(read_field "$gate" next_stage) == 2 ]]; then
    scheme=$(read_field "$gate" stage2_schedule)
    for arm in T1_beta25_80s T2_beta25_relaxed; do
        "$rx" -u stage2/train.py --arm "$arm"
        arm_dir="/root/a7/stage2/$arm"
        for schedule in S0_baseline "$scheme"; do
            "$rx" -u stage2/render.py --arm-root "$arm_dir" --scheme "$schedule"
            dir="$arm_dir/render/${arm}__${schedule}"
            "$eval_py" -u evaluation/score.py --manifest "$dir/manifest.csv" --image-root /root/a7 \
                --reference-root /root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference \
                --output "$dir/scores.csv" --evaluator /root/a7/inputs/evaluate_ultralow.py
        done
    done
    "$eval_py" evaluation/stage2_gate.py --stage1 /root/a7/stage1_pilot --stage2 /root/a7/stage2
    if [[ $(read_field stage2/stage2_gate_comparison.json passed) == False ]]; then
        echo 'Stage 2 concluded with no passing configuration.'
        exit 0
    fi
    "$rx" -u stage3/full.py --mode refit
fi
"$rx" -u stage3/full.py --mode verify-only
"$rx" -u stage3/full.py --mode render
bash stage3/analyze.sh
