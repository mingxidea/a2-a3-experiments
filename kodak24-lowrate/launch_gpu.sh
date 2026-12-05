#!/usr/bin/env bash
set -euo pipefail
umask 077

code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cloud=${VAA_CLOUD_ROOT:-/root/cloud-storage}
run_root=${KODAK_RUN_ROOT:-$(dirname -- "$code_dir")}
original=${KODAK_ORIGINAL:-$cloud/A3-kodak24-new10-20261203}
python_bin=${KODAK_PYTHON:-/root/miniconda3/envs/app/bin/python}
export A3_NEW10_ROOT=${A3_NEW10_ROOT:-$cloud/A3-new10-20261202}
export A3_RD_ROOT=${A3_RD_ROOT:-$cloud/A3-rd-k32768-20261202}
export A3_REVIEW_ROOT=${A3_REVIEW_ROOT:-$cloud/A3-review-20261202}
export VAA_CODE_ROOT=${VAA_CODE_ROOT:-$cloud/kodak-style-routes-20261127/full24_baseline}
export PYTHONPATH="$VAA_CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TQDM_DISABLE=1

mkdir -p -- "$run_root/logs"
exec 9>"$run_root/.launch.lock"
flock -n 9 || { echo 'Another launch is active'; exit 1; }
phase=preflight
status() {
    printf 'state=%s\nphase=%s\npid=%s\ntime=%s\nexit_code=%s\n' \
        "$1" "$phase" "$$" "$(date -u +%FT%TZ)" "${2:-}" >"$run_root/status.tmp"
    mv -- "$run_root/status.tmp" "$run_root/status"
}
on_exit() {
    rc=$?
    if (( rc == 0 )); then status complete 0; else status failed "$rc"; fi
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
runner=("$python_bin" -u "$code_dir/run.py" --kodak-root "$original" --work "$run_root/results")
status running
"${runner[@]}" --mode preflight
phase=R015_pilot
status running
"${runner[@]}" --point R015 --source kodim03
phase=full_grid
status running
"${runner[@]}"
