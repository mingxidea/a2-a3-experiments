#!/usr/bin/env bash
# Run from the server after upload. launch_from_local.sh provides nohup and log redirection.
set -eEuo pipefail
umask 077

pack=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
commit=8996816a23c95a3c0af8db90f122f9b0b1f2364d
remote=https://github.com/mingxidea/a2-a3-experiments.git
pipeline=results/A3/new10-pipeline
dataset=results/style-modeling-data/dataset
joint=results/A3/joint-topiq-fr
ratings="$pack/data/ratings_derived_reconstructed.csv"
ratings_sha=f28a44efd91dc67f468cece3a41232660d06c8ea2971576ad9a91a662e4dac9e
nr_weight=cfanet_nr_koniq_res50-9a73138b.pth
fr_weight=cfanet_fr_kadid_res50-2c4cc61d.pth
nr_sha=9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c
fr_sha=2c4cc61d1377b16d3ae85e19b7c0bb46ab70f285aada61a42692ef7908765c5e

usage() {
  cat <<'EOF'
Usage: bash start_server.sh
Run in an authenticated SSH session or through launch_from_local.sh.

Optional environment:
  TOPIQ_WORK_ROOT             persistent run root, default <pack>/server-work
  TOPIQ_PYTHON                Python 3.11+ executable with an existing CUDA stack
  TOPIQ_REPO                  existing clean checkout of the pinned commit
  TOPIQ_GIT_URL               authenticated Git clone URL, default GitHub HTTPS
  TOPIQ_ASSET_ROOT            restored image root, default <work>/assets
  TOPIQ_ASSET_MIRROR          copy verified assets from a local mirror
  TOPIQ_CUDA_WHEELS           auto (default), cu124, cu128, or off
  TOPIQ_BATCH                 common batch size, default 4
  TOPIQ_EPOCHS                common epoch limit, default 12
  TOPIQ_WORKERS              PyTorch loader workers, default 0
  TOPIQ_ASSET_WORKERS        restore workers, default 8
  TOPIQ_BOOTSTRAP_SAMPLES     development comparison draws, default 2000
Existing completed runs are validated and reused. Change the work root to change
the experiment configuration. Interrupted training reruns in a new attempt.
EOF
}

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# == 0 ]] || { usage >&2; exit 2; }
[[ $(uname -s) == Linux ]] || fail "This script needs a Linux NVIDIA CUDA server."
for command in flock git curl sha256sum nvidia-smi; do
  command -v "$command" >/dev/null || fail "Missing server command: $command"
done
export GIT_TERMINAL_PROMPT=0
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

work=${TOPIQ_WORK_ROOT:-"$pack/server-work"}
mkdir -p -- "$work"
work=$(cd -- "$work" && pwd)
repo=${TOPIQ_REPO:-"$work/repo"}
assets=${TOPIQ_ASSET_ROOT:-"$work/assets"}
runs="$work/runs"
mkdir -p -- "$runs" "$work/attempts" "$assets"
assets=$(cd -- "$assets" && pwd)
printf 'Work root: %s\n' "$work"
exec 9>"$work/.run.lock"
flock -n 9 || fail "A runner already holds $work/.run.lock"
phase=bootstrap
status() {
  printf 'state=%s\nphase=%s\npid=%s\ntime=%s\nexit_code=%s\n' "$1" "$phase" "$$" \
    "$(date -u +%FT%TZ)" "${2:-}" > "$work/status.tmp"
  mv -f -- "$work/status.tmp" "$work/status"
}
finish() {
  rc=$?
  if [[ $rc == 0 ]]; then status complete 0; else status failed "$rc"; fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start_phase() { phase=$1; status running; printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$phase"; }
start_phase bootstrap

batch=${TOPIQ_BATCH:-4}
epochs=${TOPIQ_EPOCHS:-12}
workers=${TOPIQ_WORKERS:-0}
asset_workers=${TOPIQ_ASSET_WORKERS:-8}
draws=${TOPIQ_BOOTSTRAP_SAMPLES:-2000}
for option in "$batch" "$epochs" "$workers" "$asset_workers" "$draws"; do
  [[ $option =~ ^(0|[1-9][0-9]{0,7})$ ]] || fail "Expected nonnegative integer run settings"
done
((batch >= 2 && epochs >= 1 && asset_workers >= 1 && draws >= 2)) || fail "Invalid batch, epoch, worker, or bootstrap setting"
printf '%s  %s\n' "$ratings_sha" "$ratings" | sha256sum --check --status || fail "Packaged R01 CSV is missing or differs from the verified file"
nvidia-smi -L || fail "No accessible NVIDIA GPU. Check the rental image and GPU assignment."
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
cuda_driver=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -n 1)
base_python=
if [[ -n ${TOPIQ_PYTHON:-} ]]; then
  base_python=$(command -v -- "$TOPIQ_PYTHON") || fail "TOPIQ_PYTHON does not name an executable"
else
  for candidate in python python3 python3.12 python3.11; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; assert sys.version_info >= (3, 11)' 2>/dev/null; then
      base_python=$(command -v "$candidate")
      break
    fi
  done
fi
[[ -n $base_python ]] || fail "Install Python 3.11+ and its venv package in the server image."
"$base_python" -c 'import sys; assert sys.version_info >= (3, 11)' || fail "TOPIQ_PYTHON must run Python 3.11+."
gpu_probe() {
  "$1" - <<'PY'
import torch
import torchvision
assert torch.cuda.is_available(), f"PyTorch {torch.__version__} cannot access CUDA ({torch.version.cuda})"
a = torch.randn(4, 4, device="cuda", requires_grad=True)
(a @ a).sum().backward()
boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda")
torchvision.ops.nms(boxes, torch.ones(1, device="cuda"), 0.5)
torch.cuda.synchronize()
print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name())
PY
}
deps_probe() {
  "$1" -c 'import numpy, scipy, PIL, requests, timm; from pyiqa.archs.topiq_arch import CFANet; assert hasattr(CFANet, "forward_cross_attention")'
}
py=$base_python
if ! { gpu_probe "$py" && deps_probe "$py"; }; then
  start_phase python-environment
  if [[ ! -x $work/venv/bin/python ]]; then
    "$base_python" -m venv --system-site-packages "$work/venv" ||
      fail "Could not create venv. Use a rental image with Python venv support."
  fi
  py="$work/venv/bin/python"
  if ! gpu_probe "$py"; then
    wheel=${TOPIQ_CUDA_WHEELS:-auto}
    if [[ $wheel == auto ]]; then
      wheel=cu124
      if [[ $cuda_driver =~ ^([0-9]+)\.([0-9]+)$ ]] &&
        (( BASH_REMATCH[1] > 12 || (BASH_REMATCH[1] == 12 && BASH_REMATCH[2] >= 8) )); then
        wheel=cu128
      fi
    fi
    case "$wheel" in
      cu124) torch_pin=2.5.1; vision_pin=0.20.1 ;;
      cu128) torch_pin=2.7.1; vision_pin=0.22.1 ;;
      off) fail "Provide a working CUDA torch/torchvision pair with TOPIQ_PYTHON or enable the wheel bootstrap." ;;
      *) fail "Invalid TOPIQ_CUDA_WHEELS value: $wheel" ;;
    esac
    "$py" -m pip install --upgrade "torch==$torch_pin+$wheel" "torchvision==$vision_pin+$wheel" \
      --index-url "https://download.pytorch.org/whl/$wheel"
    gpu_probe "$py" || fail "CUDA wheel probe failed. Use a server image with a compatible working NVIDIA driver and CUDA PyTorch."
  fi
  if ! deps_probe "$py"; then
    "$py" - <<'PY' > "$work/torch-constraints.txt"
import torch, torchvision
print(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}")
PY
    "$py" -m pip install --constraint "$work/torch-constraints.txt" 'pyiqa==0.1.13' 'numpy<2' 'scipy>=1.10' 'Pillow>=9.1'
    deps_probe "$py" || fail "PyIQA or a required dependency could not be imported. Supply the working project Python."
    gpu_probe "$py" || fail "PyTorch/torchvision CUDA stopped working after dependency setup."
  fi
fi
"$py" - <<'PY' > "$work/environment.txt"
import importlib.metadata as metadata
import sys, torch, torchvision
print(sys.executable, sys.version.replace("\n", " "))
print("CUDA", torch.version.cuda, torch.cuda.get_device_name(), torch.backends.cudnn.version())
for name in ("torch", "torchvision", "pyiqa", "timm", "numpy", "scipy", "Pillow", "requests"):
    print(name, metadata.version(name))
PY
cat -- "$work/environment.txt"

start_phase pinned-source
if [[ -z ${TOPIQ_REPO:-} ]]; then
  if [[ ! -d $repo/.git ]]; then
    [[ ! -e $repo ]] || fail "$repo exists and is not the managed Git repository."
    git init --quiet "$repo"
    git -C "$repo" remote add origin "${TOPIQ_GIT_URL:-$remote}"
    git -C "$repo" config remote.origin.promisor true
    git -C "$repo" config remote.origin.partialclonefilter blob:none
  fi
  if [[ $(git -C "$repo" rev-parse --verify HEAD 2>/dev/null || true) != "$commit" ]]; then
    [[ -z $(git -C "$repo" rev-parse --verify HEAD 2>/dev/null || true) ]] ||
      fail "Managed repository has an unexpected HEAD; use a fresh TOPIQ_WORK_ROOT."
    git -C "$repo" fetch --depth 1 --filter=blob:none origin "$commit" ||
      fail "Cannot fetch the exact private/public project commit. Configure GitHub credentials on the server or point TOPIQ_REPO at an existing checkout."
    GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" -c core.autocrlf=false sparse-checkout set --no-cone --stdin <<EOF
/preference_model/__init__.py
/preference_model/data.py
/preference_model/omni22/__init__.py
/preference_model/omni22/files.py
/preference_model/omni22/topiq.py
/preference_model/omni22/new_topiq_fr.py
/$pipeline/style_topiq.py
/$pipeline/style_topiq_frozen.json
/$pipeline/style_topiq_nr.pt
/$pipeline/style_topiq_fr.pt
/$dataset/restore_omni.py
/$dataset/omni/image-index.csv
/$dataset/omni/phase2-split.csv
/$dataset/omni/source_pairs.csv
/$dataset/omni/ratings.csv
/$joint/dev_pairs.csv
/$joint/content_calibration.json
EOF
    GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" -c core.autocrlf=false checkout --quiet --detach FETCH_HEAD
  fi
fi
repo=$(cd -- "$repo" && pwd)
[[ $(git -C "$repo" rev-parse HEAD) == "$commit" ]] || fail "Expected pinned project commit $commit in $repo."
git -C "$repo" diff --quiet HEAD -- || fail "The pinned project checkout has modified tracked files."
for mode in nr fr; do
  ckpt="$pipeline/style_topiq_$mode.pt"
  if [[ $(head -c 42 -- "$repo/$ckpt") == 'version https://git-lfs.github.com/spec/v1'* ]]; then
    git -C "$repo" lfs pull --include="$ckpt" --exclude="" ||
      fail "Checkpoint $ckpt is an LFS pointer and could not be fetched."
  fi
done
"$py" - "$repo" "$pipeline" <<'PY'
from pathlib import Path
import hashlib, json, sys
repo = Path(sys.argv[1])
root = repo / sys.argv[2]
record = json.loads((root / "style_topiq_frozen.json").read_bytes())
for spec in record["models"].values():
    path = root / spec["checkpoint"]
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == spec["checkpoint_sha256"], f"Bad archived checkpoint: {path}"
PY

start_phase official-weights
weight_dir="$repo/work/topiq/weights"
mkdir -p -- "$weight_dir"
weight_base=https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/1f172bb5a161c2d44b32785b6de9e58499c21876
download_weight() {
  local name=$1 expected=$2 path="$weight_dir/$1" part="$weight_dir/$1.topiq-part"
  if [[ -e $path ]]; then
    printf '%s  %s\n' "$expected" "$path" | sha256sum --check --status ||
      fail "Existing weight fails SHA-256: $path. Preserve it and restore the correct weight at that path."
    return
  fi
  curl --fail --location --retry 4 --retry-delay 2 --connect-timeout 15 --output "$part" "$weight_base/$name"
  printf '%s  %s\n' "$expected" "$part" | sha256sum --check --status || fail "Downloaded weight fails SHA-256: $part"
  mv -- "$part" "$path"
}
download_weight "$nr_weight" "$nr_sha"
download_weight "$fr_weight" "$fr_sha"
"$py" "$pack/topiq_data.py" --repo "$repo" --ratings "$ratings" > "$work/label-audit.tmp"
mv -f -- "$work/label-audit.tmp" "$work/label-audit.json"

start_phase train-dev-assets
restore_args=(--asset-root "$assets" --split train --split dev --workers "$asset_workers")
if [[ -n ${TOPIQ_ASSET_MIRROR:-} ]]; then restore_args+=(--mirror "$TOPIQ_ASSET_MIRROR"); fi
for attempt in 1 2 3; do
  if "$py" "$repo/$dataset/restore_omni.py" "${restore_args[@]}"; then break; fi
  [[ $attempt != 3 ]] || fail "Dataset restore still incomplete after three passes; re-run after resolving the logged errors."
  sleep 4
done

# Preserve completed jobs only when the inputs and experiment settings agree.
{
  printf '%s\n' "$commit" "$ratings_sha" "$batch" "$epochs" "$workers" "$draws"
  sha256sum -- "$pack"/topiq_*.py
  cat -- "$work/environment.txt"
} | sha256sum | cut -d ' ' -f1 > "$work/config.tmp"
if [[ -e $work/config.sha256 ]]; then
  cmp -s "$work/config.sha256" "$work/config.tmp" ||
    fail "Environment or experiment settings changed; choose a new TOPIQ_WORK_ROOT."
  rm -f -- "$work/config.tmp"
else
  mv -- "$work/config.tmp" "$work/config.sha256"
fi

common=(--repo "$repo" --ratings "$ratings")
train_common=("${common[@]}" --asset-root "$assets" --batch-size "$batch" --epochs "$epochs" --workers "$workers" --device cuda)
completed() {
  [[ -d $1 ]] || return 1
  [[ -f $1/.complete ]] && (cd -- "$1" && sha256sum --check --status .complete) ||
    fail "Existing result directory is incomplete or changed: $1."
}
record_complete() {
  local stage=$1 destination=$2
  shift 2
  (cd -- "$stage" && sha256sum -- "$@" > .complete)
  mv -T -- "$stage" "$destination"
}
train_job() {
  local name=$1 mode=$2 variant=$3 init=$4 kind=$5
  local destination="$runs/$name" work_attempt
  local -a extra=() files=(protocol.json)
  start_phase "$name"
  if completed "$destination"; then echo "Reusing $destination"; return; fi
  work_attempt=$(mktemp -d "$work/attempts/$name.XXXXXXXX")
  if [[ $init != archive ]]; then extra+=(--init "$init"); fi
  if [[ $kind == smoke ]]; then
    extra+=(--smoke-only)
    files+=(gradient_smoke.json)
  else
    files+=(dev_predictions.csv dev_report.json)
    if [[ $variant != frozen-v1 ]]; then files+=(best.pt gradient_smoke.json dev_trace.json); fi
  fi
  "$py" "$pack/topiq_train.py" "${train_common[@]}" --mode "$mode" --variant "$variant" \
    "${extra[@]}" --output "$work_attempt/result"
  record_complete "$work_attempt/result" "$destination" "${files[@]}"
  rmdir -- "$work_attempt"
}
compare_job() {
  local name=$1 mode=$2 stage destination="$runs/$1-comparison"
  local -a extra=()
  start_phase "$name-comparison"
  if completed "$destination"; then echo "Reusing $destination"; return; fi
  stage=$(mktemp -d "$work/attempts/$name-comparison.XXXXXXXX")
  if [[ $mode == fr ]]; then extra+=(--reference-mismatch); fi
  CUDA_VISIBLE_DEVICES= "$py" "$pack/topiq_evaluate.py" "${common[@]}" \
    --baseline "$runs/$mode-v1/dev_predictions.csv" --candidate "$runs/$name/dev_predictions.csv" \
    --bootstrap-samples "$draws" "${extra[@]}" --output "$stage/report.json"
  record_complete "$stage" "$destination" report.json
}

train_job nr-smoke nr layer3+4 official smoke
train_job fr-smoke fr layer4 official smoke
train_job fr-transfer-smoke fr layer4 transfer-nr smoke
train_job nr-v1 nr frozen-v1 archive full
train_job fr-v1 fr frozen-v1 archive full
for variant in post-attention layer4 layer3+4; do
  train_job "nr-$variant" nr "$variant" official full
  compare_job "nr-$variant" nr
done
for init in official transfer-nr; do
  for variant in head-only post-attention layer4; do
    train_job "fr-$init-$variant" fr "$variant" "$init" full
    compare_job "fr-$init-$variant" fr
  done
done
start_phase fr-component-dev
if ! completed "$runs/fr-component-dev"; then
  stage=$(mktemp -d "$work/attempts/fr-component-dev.XXXXXXXX")
  CUDA_VISIBLE_DEVICES= "$py" "$pack/topiq_fr_content.py" "${common[@]}" \
    --nr-predictions "$runs/nr-v1/dev_predictions.csv" --include-joint \
    --output "$stage/report.json" --scores-csv "$stage/scores.csv"
  record_complete "$stage" "$runs/fr-component-dev" report.json scores.csv
fi
phase=finished
printf '\nResults: %s\n' "$runs"
