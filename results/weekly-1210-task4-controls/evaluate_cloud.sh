#!/usr/bin/env bash
set -euo pipefail
work="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stage0="$work/stage0"
cloud="${VAA_CLOUD_ROOT:-/root/cloud-storage}"
py=/tmp/a5-nr-env/bin/python
evaluator="${TASK4_EVALUATOR:-/root/a7/inputs/evaluate_ultralow.py}"
refs="$cloud/A3-kodak24-lowrate-20261205/results/reference"
rx="$cloud/A2-kodak24/received"
edition="${1:?pass mismatch or indep}"
out="$work/evaluation/$edition"
mkdir -p "$out"
export A6_WORK="$out/work"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
case "$edition" in
    mismatch)
        "$py" -B "$work/evaluate_controls.py" --stage0-code "$stage0" prepare \
            --stage0-csv "$stage0/baseline_12rate_fr_full.csv" --references "$refs" \
            --images "$cloud/A3-kodak24-lowrate-20261205/results/render/out" --out "$out"
        inputs="$out/mismatch_inputs.csv"
        ;;
    indep)
        inputs="$out/indep_inputs.csv"
        "$py" -B "$work/evaluate_controls.py" --stage0-code "$stage0" check-indep \
            --stage0-csv "$stage0/baseline_12rate_fr_full.csv" --input "$work/indep/manifest.csv" \
            --style-prompts "$rx/style_prompts.json" --output "$inputs"
        ;;
    *)
        echo "Expected mismatch or indep" >&2
        exit 2
        ;;
esac
"$py" -B "$work/evaluate_controls.py" --stage0-code "$stage0" fr \
    --input "$inputs" --device "${TASK4_FR_DEVICE:-cpu}" --output "$out/fr.csv"
"$py" -B "$evaluator" --mode free --input "$inputs" --asset-root / \
    --device "${TASK4_NEURAL_DEVICE:-cpu}" --output "$out/neural.csv"
"$py" -B "$work/evaluate_controls.py" --stage0-code "$stage0" stitch \
    --input "$inputs" --fr "$out/fr.csv" --neural "$out/neural.csv" \
    --output "$out/control4a_${edition}_scores.csv"
