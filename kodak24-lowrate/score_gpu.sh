#!/usr/bin/env bash
set -euo pipefail
umask 077

code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
run_root=${KODAK_RUN_ROOT:-$(dirname -- "$code_dir")}
kit=${KODAK_SCORE_KIT:-$run_root/scoring-inputs}
py=${KODAK_SCORE_PYTHON:-/root/kodak24-lowrate-tools/score-venv/bin/python}
old_assets=${VAA_CLOUD_ROOT:-/root/cloud-storage}
generated=$run_root/results
manifest=$generated/render/rows.json
repo=$kit/a2-a3-experiments
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
exec 9>"$run_root/.scoring.lock"
flock -n 9 || { echo 'A scoring process is active'; exit 1; }

if [[ ${1:-} == --wait ]]; then
    while ! grep -qx 'state=complete' "$run_root/status"; do
        if grep -qx 'state=failed' "$run_root/status"; then
            echo 'Generation stopped. Check generation.log before re-running scoring.'
            exit 1
        fi
        sleep 30
    done
fi
if [[ -d "$run_root/evaluation" ]]; then
    (cd "$run_root/evaluation" && sha256sum --quiet -c SHA256SUMS)
    exit 0
fi

work=$(mktemp -d "$run_root/.evaluate.XXXXXXXX")
cd "$kit"
"$py" kodak24-lowrate/score_results.py prepare --manifest "$manifest" --asset-root "$generated" --output "$work/scoring-input.csv"
score_batch() {
    local inputs=$1 assets=$2 prefix=$3
    "$py" style-topiq-r01-training/topiq_predict.py --repo "$repo" \
        --checkpoint results-r01/nr-post-attention-b8-e24/best.pt \
        --checkpoint-sha256 73dfd59e658b6a84548fc2ee629fe0c017054570a8db8a6c2a6638e61bcaf348 \
        --asset-root "$assets" --input "$inputs" --output "$work/${prefix}nr.csv" --device cuda --batch-size 4
    "$py" fr-r02/fr_predict.py --repo "$repo" --base results-r01/fr-transfer-nr-post-attention/best.pt \
        --head results-fr-r02/fit/a05.pt --asset-root "$assets" --input "$inputs" \
        --output "$work/${prefix}fr.csv" --device cuda --batch-size 4
}
score_batch "$work/scoring-input.csv" "$generated" ""
score_batch results-r01/kodak24-input.csv "$old_assets" old-
"$py" kodak24-lowrate/legacy_check.py --asset-root "$old_assets" --nr "$work/old-nr.csv" \
    --fr "$work/old-fr.csv" --output "$work/legacy-validation.json"
"$py" kodak24-lowrate/score_results.py summarize --manifest "$manifest" --asset-root "$generated" \
    --nr "$work/nr.csv" --fr "$work/fr.csv" --old-manifest fr-r02/archive/kodak24/inventory.json \
    --old-nr "$work/old-nr.csv" --old-fr "$work/old-fr.csv" --output "$work/scoring-summary"
"$py" kodak24-lowrate/dinov2_scores.py --repo "$repo" --manifest "$manifest" --asset-root "$generated" \
    --old-input results-r01/kodak24-input.csv --old-asset-root "$old_assets" --output "$work/dinov2"
"$py" kodak24-lowrate/rate_gains.py --scores "$work/scoring-summary/scores.csv" \
    --dinov2 "$work/dinov2/dinov2_scores.csv" --old-nr "$work/old-nr.csv" --old-fr "$work/old-fr.csv" \
    --output "$work/rate-gains"
(cd "$work" && find . -type f \( -name '*.csv' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS && sha256sum --quiet -c SHA256SUMS)
mv -T -- "$work" "$run_root/evaluation"
echo 'All four new rates scored and verified.'
