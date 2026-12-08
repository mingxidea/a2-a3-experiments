"""Extend the archived 1/4-scale Kodak VTM 24.0 grid at QP 44, 45, 46, 47 and 51."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--jobs", type=int, default=3)
parser.add_argument("--qps", type=int, nargs="+", default=[44,45,46,47,51])
parser.add_argument("--manifest", default="extension_vtm.csv")
args = parser.parse_args()
repo = args.repo.resolve()
frozen = repo / "results/A2-codec-demo/baselines-resampled/vtm_resampled.py"
spec = importlib.util.spec_from_file_location("archived_vtm", frozen)
codec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codec)
protocol = json.loads(codec.TRACK_A.read_bytes())
protocol["receipt_name"] = codec.TRACK_A.name
for key in ("encoder", "decoder", "ffmpeg", "config"):
    assert hashlib.sha256(Path(protocol[key]).read_bytes()).hexdigest() == protocol[key + "_sha256"]
# The archived implementation uses ROOT only to express artifact paths in returned receipts.
# Rebase its path rendering across Windows volumes; encoding and decoding code is unchanged.
source = frozen.read_text("utf-8-sig")
for field in ("image", "reference", "stream"):
    source = source.replace(field + ".relative_to(ROOT).as_posix()", field + ".as_posix()")
exec(compile(source, str(frozen), "exec"), codec.__dict__)
codec.HERE = OUT / "extension-assets"
def encode(job):
    source, qp = job
    row = codec.encode(source, 25, qp, protocol)
    row.update(base_codec="vtm_yuv444", variant="a5_resampled")
    for key in ("image", "stream"):
        row[key] = Path(row[key]).relative_to(OUT).as_posix()
    row["reference"] = Path(row["reference"]).relative_to(repo).as_posix()
    return row

jobs = [(f"kodim{i:02}", qp) for qp in args.qps for i in range(1,25)]
with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    rows = list(pool.map(encode,jobs))
for r in rows:
    assert r["bpp"] == (OUT/r["stream"]).stat().st_size*8/393216
with (OUT/args.manifest).open("w", newline="", encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
print({qp:max(r["bpp"] for r in rows if r["setting"].endswith(str(qp))) for qp in args.qps})
