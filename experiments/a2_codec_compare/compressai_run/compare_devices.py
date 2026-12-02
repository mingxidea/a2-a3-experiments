"""Audit the original GPU pilot against the validated CPU stream in each cell."""
from pathlib import Path
import csv
import math
import numpy as np
from PIL import Image
import json
import hashlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def pixels(p):
    return np.asarray(Image.open(p).convert("RGB"),dtype=np.float64)
def psnr(a,b):
    return -10*math.log10(np.square((a-b)/255).mean())

def main():
    rows=[]
    for path in sorted((HERE/"decoded-cpu").glob("*/*.bin")):
        pilot=HERE/"decoded"/path.parent.name/path.name
        source,style=path.parent.name.split("--")
        x=pixels(ROOT/"results/A2/outputs"/source/(style+".png"))
        cpu_ref=json.loads(path.with_suffix(".json").read_bytes())
        gpu_psnr=psnr(x,pixels(pilot.with_suffix(".png")))
        cpu_psnr=psnr(x,pixels(path.with_suffix(".png")))
        rows.append(dict(source=source,style=style,quality=cpu_ref["setting"],
                         gpu_psnr=gpu_psnr,cpu_psnr=cpu_psnr,delta_db=cpu_psnr-gpu_psnr,
                         cpu_bytes=path.stat().st_size,gpu_bytes=pilot.stat().st_size,
                         stream_equal=path.read_bytes()==pilot.read_bytes(),
                         **{k:v for k,v in cpu_ref.items() if k.startswith(("forward_","different_"))}))
    assert len(rows)==72
    with (HERE/"gpu-diagnostic.csv").open("w", encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out, fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
    for r in rows:
        if abs(r['delta_db'])>1: print(r['source'],r['style'],r['quality'],round(r['gpu_psnr'],2),round(r['cpu_psnr'],2))
    print("max forward discrepancy",max(r["forward_max_error"] for r in rows))
    print("all PNG difference count",sum(r["different_u8_count"] for r in rows))
    p=HERE/"protocol.json"
    spec=json.loads(p.read_bytes())
    for k in ("returned_archive_sha256","device","worker_sha256","worker"):
        spec.pop(k,None)
    spec.update(device="CPU only; host includes RTX 4090",
                cpu_interop_threads=1,cpu_intraop_threads=1,deterministic_algorithms=True,
                worker="experiments/a2_codec_compare/compressai_run/cpu_worker.py",
                worker_sha256=hashlib.sha256((HERE/"cpu_worker.py").read_bytes()).hexdigest(),
                reference="model.eval()(padded_rgb)['x_hat'] clamped to [0,1] against real entropy-decoded stream",
                max_abs_float_discrepancy=max(r["forward_max_error"] for r in rows),
                max_uint8_discrepancy=max(r["forward_u8_max_error"] for r in rows),
                original_gpu_pilot="diagnostics only")
    p.write_text(json.dumps(spec,indent=2),encoding="utf-8")

if __name__=="__main__":main()
