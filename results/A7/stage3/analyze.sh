#!/usr/bin/env bash
# Run only after full.py has atomically closed the selected 2,880-image manifest.
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
work="${A7_WORK:-/root/a7}"
test -s "$work/stage3_kodak24/manifest.csv" || {
    echo "Locked full render manifest is missing: $work/stage3_kodak24/manifest.csv" >&2
    exit 2
}
export PYTHONDONTWRITEBYTECODE=1
"/tmp/a5-nr-env/bin/python" "$here/score_full.py" --work "$work" --device "${A7_EVAL_DEVICE:-cpu}"
"/tmp/a5-nr-env/bin/python" "$here/summarize.py" --work "$work"
