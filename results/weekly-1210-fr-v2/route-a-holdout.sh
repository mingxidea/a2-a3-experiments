#!/usr/bin/env bash
set -euo pipefail

gate="$(realpath "${1:?pass the verified development route-a-gate.json}")"
render_python="${2:?pass the Python executable used for the development GPU renders}"
root=/root/weekly-1210/fr-v2
tools="$root/score-tools"
a7=/root/a7
out="$root/holdout"
reference=/root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference
score_python=/tmp/a5-nr-env/bin/python

winner="$("$score_python" - "$gate" <<'PY'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_bytes())
winner = data.get("winner")
schemes = {"E1_mild_comp", "E2_2step_neutral_comp", "E3_style_preserving_boost"}
if (data.get("population") != "development" or data.get("rows_per_scheme") != 60
        or winner not in schemes or winner not in data.get("qualified", [])
        or not schemes <= data.get("score_sha256", {}).keys()
        or not data.get("panels", {}).get(winner, {}).get("minimum_gate_pass")):
    raise SystemExit("Development gate does not name an eligible winner")
print(winner)
PY
)"

export PYTHONDONTWRITEBYTECODE=1 USE_TF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VAA_CODE_ROOT=/root/cloud-storage/kodak-style-routes-20261127/full24_baseline
export CLIPCSD_ROOT=/root/weekly-1210/clipcsd-root
export A6_CLIPCSD_CLI="$a7/inputs/reproduce/clipcsd/clip_csd_a6.py"
export A6_LPIPS_CLI="$a7/inputs/reproduce/lpips/lpips_a6.py"
export A6_LPIPS_HUB=/root/weekly-1210/task4/torch/hub TORCH_HOME=/root/weekly-1210/task4/torch
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

render_args=("$tools/route_a_render.py" "$a7" "$out" "$winner"
             --holdout-gate "$gate" --s0-root "$a7/confirmation")
"$render_python" "${render_args[@]}" --verify-only
"$render_python" "${render_args[@]}"

arm="$out/$winner"
scores="$out/scores/$winner"
mkdir -p "$scores"
# The rendered manifest already contains canonical absolute paths under the verified roots.
"$score_python" -B "$tools/route_a_score.py" "$tools/a7-code" holdout \
    --manifest "$arm/manifest.csv" --image-root "$arm" --reference-root "$reference" \
    --evaluator "$a7/inputs/evaluate_ultralow.py" \
    --device "${HOLDOUT_SCORE_DEVICE:-cpu}" --output "$scores/scores.csv"

# Pull this small archive for a report with receipt integrity and all 144 paired scores.
# PNGs remain under $arm for visual inspection or independent pixel recomputation.
if [[ "$gate" != "$out/route-a-gate.json" ]]; then
    cp "$gate" "$out/route-a-gate.json"
fi
(
    cd "$out"
    mapfile -t receipts < <(find "$winner" -mindepth 2 -maxdepth 2 -type f -name '*.json' | sort)
    test "${#receipts[@]}" -eq 144
    tar -czf route-a-holdout-evidence.tar.gz route-a-gate.json wire_audit.csv \
        s0_equivalence.json S0_baseline/manifest.csv "$winner/manifest.csv" \
        "scores/$winner/scores.csv" "scores/$winner/scores.receipt.json" "${receipts[@]}"
)
sha256sum "$out/route-a-holdout-evidence.tar.gz"
