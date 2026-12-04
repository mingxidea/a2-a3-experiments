#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${TOPIQ_LAUNCH_DIR:-$(dirname "$0")}"
work=$PWD/server-work
runs=$work/runs
py=$work/venv/bin/python
repo=${TOPIQ_REPO:-"$work/repo"}
common=(--repo "$repo" --ratings "$PWD/data/ratings_derived_reconstructed.csv")
exec 8>"$work/.refine.lock"
flock -n 8
until [[ -f launch.exit ]]; do sleep 10; done
[[ $(cat launch.exit) == 0 ]]
best_branch(){
  "$py" - "$mode" "$runs" "$1" <<'PY'
import json,sys
from pathlib import Path
mode,run_path,phase=sys.argv[1:]
candidates=[]
for receipt in Path(run_path).glob(mode+'-*/dev_report.json'):
    report=json.loads(receipt.read_bytes())
    if report['variant']=='frozen-v1' or (phase=='primary' and receipt.parent.name.endswith('-b8-e24')):
        continue
    candidates.append((report['dev']['macro']['srcc'],receipt.parent.name))
assert len(candidates)==({'nr':3,'fr':6}[mode]+(phase=='final')),candidates
print(max(candidates)[1])
PY
}
for mode in nr fr; do
  winner=$(best_branch primary)
  branch=$winner-b8-e24
  baseline=$runs/$mode-v1/dev_predictions.csv
  original=$runs/$winner/dev_report.json
  variant=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["variant"])' "$original")
  init=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["init"])' "$original")
  echo "Refining $winner -> $branch"
  if [[ ! -f $runs/$branch/.complete ]]; then
    temp=$(mktemp -d "$work/attempts/refine-XXXXXXXX")
    "$py" topiq_train.py "${common[@]}" --mode "$mode" --variant "$variant" --init "$init" --asset-root "$work/assets" --device cuda --epochs 24 --batch-size 8 --workers 4 --output "$temp/result"
    (cd "$temp/result" && sha256sum best.pt dev_report.json dev_predictions.csv dev_trace.json protocol.json gradient_smoke.json > .complete)
    mv -T "$temp/result" "$runs/$branch"
    rmdir "$temp"
  fi
  mismatch=()
  if [[ $mode == fr ]]; then mismatch+=(--reference-mismatch); fi
  dest=$runs/$branch-comparison
  if [[ ! -d $dest ]]; then
    tmp=$(mktemp -d "$work/attempts/refine-compare-XXXXXXXX")
    "$py" topiq_evaluate.py "${common[@]}" --baseline "$baseline" --candidate "$runs/$branch/dev_predictions.csv" --bootstrap-samples 2000 "${mismatch[@]}" --output "$tmp/report.json"
    (cd "$tmp" && sha256sum report.json > .complete)
    mv -T "$tmp" "$dest"
  fi
done
mkdir -p "$work/kodak24"
for mode in nr fr; do
  best=$(best_branch final)
  echo "Kodak24 selected $mode $best"
  printf '%s\n' "$best" > "$work/kodak24/$mode-selected.txt"
  if [[ ! -f $work/kodak24/$mode.csv ]]; then
    "$py" topiq_predict.py --repo "$repo" --checkpoint "$runs/$best/best.pt" --asset-root /root/cloud-storage --input kodak24-input.csv --output "$work/kodak24/$mode.csv" --device cuda --batch-size 8
  fi
done
"$py" topiq_kodak24_summary.py --nr "$work/kodak24/nr.csv" --fr "$work/kodak24/fr.csv" --output "$work/kodak24/summary.csv"
