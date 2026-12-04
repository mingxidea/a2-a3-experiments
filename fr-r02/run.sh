#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
r01=$(cd style-topiq-r01-training && pwd -P)
py="$r01/server-work/venv/bin/python"
repo=${TOPIQ_REPO:-/root/style-topiq-r01/verified-repo}
base="$r01/server-work/runs/fr-transfer-nr-post-attention/best.pt"
ratings="$r01/data/ratings_derived_reconstructed.csv"
export PYTHONPATH="$PWD/fr-r02:$r01${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$PWD/degraded" ]]; then export FR_R02_DEGRADED_CACHE="$PWD/degraded"; fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
mkdir -p output
exec 9>output/.lock
flock -n 9
if [[ ! -d output/fit ]]; then
  "$py" fr-r02/fr_fit.py --repo "$repo" --ratings "$ratings" --assets "$r01/server-work/assets" --base "$base" --output output/fit --workers 4 --verify-workers 12
fi
if [[ ! -f output/dev-report.json ]]; then
  args=()
  for path in output/fit/a*.csv; do
    name=$(basename "$path" .csv)
    args+=(--candidate "$name" "$path")
  done
  "$py" fr-r02/fr_eval.py --repo "$repo" --ratings "$ratings" --original output/fit/original.csv "${args[@]}" --output output/dev-report.json
fi
winner=$("$py" -c 'import json; print(json.load(open("output/dev-report.json"))["selection"]["selected"] or "")')
[[ -n $winner ]] || { echo "No eligible winner"; exit 4; }
printf '%s\n' "$winner" > output/selected.txt
echo "Kodak24 using $winner"
if [[ ! -f output/kodak-paired.csv ]]; then
  "$py" fr-r02/fr_kodak.py score --repo "$repo" --asset-root /root/cloud-storage --input "$r01/kodak24-input.csv" --base-checkpoint "$base" --base-sha256 9dc200756fa7197bbdccf9af0ed66946bd54f07307d77ff9ac040df5eb716fa9 --content-head "output/fit/$winner.pt" --output output/kodak-paired.csv --batch-size 8
fi
if [[ ! -f output/kodak-report.json ]]; then
  "$py" fr-r02/fr_kodak.py report --predictions output/kodak-paired.csv --output output/kodak-report.json
fi
if [[ ! -f output/crop-paired.csv ]]; then
  "$py" fr-r02/fr_target_crop.py score --repo "$repo" --asset-root /root/cloud-storage --input "$r01/kodak24-input.csv" --base-checkpoint "$base" --base-sha256 9dc200756fa7197bbdccf9af0ed66946bd54f07307d77ff9ac040df5eb716fa9 --content-head "output/fit/$winner.pt" --output output/crop-paired.csv --batch-size 8
fi
if [[ ! -f output/crop-report.json ]]; then
  "$py" fr-r02/fr_target_crop.py report --predictions output/crop-paired.csv --output output/crop-report.json
fi
echo "FR evaluation complete"
