"""Evaluate bitstream-backed Kodak panels with the project's frozen CPU scoring functions."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
WORK = ROOT/"work/weekly-1210-codecs/scores"
SCORER = ROOT/"results/A3/rd-k32768/score.py"
METRICS = ("fr","ms_ssim","dino","lpips","topiq_nr","dists","liqe")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def scorer():
    spec = importlib.util.spec_from_file_location("frozen_kodak_scorer",SCORER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def worker(args,rows,cache):
    import torch
    from PIL import Image
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.serial:
        torch.backends.mkldnn.enabled = False
    assert not torch.cuda.is_available()
    mod = scorer()
    if args.metric!="dino":
        calc = mod.build(args.metric,args.hub)
        weights = {Path(k).name:v for k,v in mod.weights(args.metric,args.hub).items()}
    else:
        a5 = ROOT/"results/A5/decoupled-eval"
        area = ROOT/"work/a6-fr-r03/input/results/A4"
        sys.path[:0] = [str(a5),str(area/"phase1-topiq-r03"),str(area/"phase0-audit")]
        sys.modules.setdefault("fcntl",ModuleType("fcntl"))
        from a5_runtime import Dino
        model = Dino({"base":area,"teacher":ROOT/"work/models/sc/dinov2-base"},"cpu")
        weights=model.hashes
        reference_features = {}
        def features(path):
            with Image.open(path) as im:
                return model.features([im.convert("RGB")])
        def calc(path,ref,style):
            if ref not in reference_features:
                reference_features[ref] = features(ref)
            a = model.pair(features(path),reference_features[ref])
            return {k:v.item() for k,v in a.items()}
    records = json.loads(cache.read_bytes()) if cache.exists() else {}
    with torch.inference_mode():
        for r in rows:
            key = r["image_sha256"]+"/"+r["reference_sha256"]
            if key not in records:
                records[key] = calc(ROOT/r["image"],ROOT/r["reference"],"")
                tmp=cache.with_suffix(".tmp")
                tmp.write_text(json.dumps(records),encoding="utf8")
                tmp.replace(cache)
    cache.with_suffix(".receipt.json").write_text(json.dumps(dict(metric=args.metric,cpu=True,
        torch=torch.__version__,scorer_sha256=sha(SCORER),weights=weights,rows=len(rows),
        current_keys=len({r["image_sha256"]+"/"+r["reference_sha256"] for r in rows}),
        serial_fallback=args.serial),indent=2),encoding="utf8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest",type=Path)
    ap.add_argument("--metrics",nargs="+",choices=METRICS,default=list(METRICS))
    ap.add_argument("--metric",choices=METRICS)
    ap.add_argument("--serial",action="store_true")
    ap.add_argument("--cached",action="store_true",help="Assemble already completed metric passes with receipt validation")
    ap.add_argument("--hub",type=Path,default=Path("M:/风格建模备份-20261119-1639/work/a2-codec-deps/torch/hub"))
    args=ap.parse_args()
    manifest=args.manifest.resolve()
    rows=read(manifest)
    work=WORK/manifest.parent.name
    work.mkdir(parents=True,exist_ok=True)
    if args.metric:
        worker(args,rows,work/(args.metric+".json"))
        return
    assert rows and len({(r["source"],r["setting"]) for r in rows})==len(rows)
    for r in rows:
        for item,digest in (("stream","stream_sha256"),("image","image_sha256"),("reference","reference_sha256")):
            assert sha(ROOT/r[item])==r[digest],(r["source"],item)
        n=(ROOT/r["stream"]).stat().st_size
        assert int(r["width"])*int(r["height"])==393216 and n==int(r["stream_bytes"])
        assert abs(n*8/393216-float(r["bpp"]))<1e-8
    vendor=[Path.home()/"AppData/Local/Temp/a3-score-packages",ROOT/"work/kodak-nr/liqe/vendor",
            ROOT/"work/topiq/vendor",ROOT]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",USE_TF="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
             PYTHONIOENCODING="utf-8",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             PYTHONPATH=os.pathsep.join(map(str,vendor)))
    receipts={}
    keys={r["image_sha256"]+"/"+r["reference_sha256"] for r in rows}
    for metric in args.metrics:
        cache=work/(metric+".json")
        receipt_path=work/(metric+".receipt.json")
        reusable=False
        if cache.exists() and receipt_path.exists():
            previous=json.loads(receipt_path.read_bytes())
            reusable=(previous.get("cpu") and previous.get("metric")==metric
                      and previous.get("scorer_sha256")==sha(SCORER)
                      and keys.issubset(json.loads(cache.read_bytes())))
        if args.cached and not reusable:
            raise RuntimeError(f"Incomplete or unverified {metric} cache for {manifest}")
        cmd=[sys.executable,"-B","-X","faulthandler",__file__,str(manifest),"--metric",metric,"--hub",str(args.hub)]
        with (work/(metric+".log")).open("ab") as log:
            retry=0
            last_count=-1
            stalled=0
            while not reusable:
                result=subprocess.run(cmd+(["--serial"] if retry else []),env=env,cwd=ROOT,stdout=log,stderr=log)
                if result.returncode==0:
                    break
                count=len(json.loads(cache.read_bytes())) if cache.exists() else 0
                stalled=stalled+1 if count==last_count else 0
                last_count=count
                retry+=1
                if result.returncode & 0xffffffff != 0xc0000005 or stalled>=2:
                    raise RuntimeError(f"{metric} failed, see {log.name}")
        receipts[metric]=json.loads((work/(metric+".receipt.json")).read_bytes())
        assert receipts[metric]["metric"]==metric and receipts[metric]["cpu"]
        assert receipts[metric]["scorer_sha256"]==sha(SCORER)
        scores=json.loads((work/(metric+".json")).read_bytes())
        for r in rows:
            r.update(scores[r["image_sha256"]+"/"+r["reference_sha256"]])
        print(metric,len(rows),flush=True)
        output=manifest.with_name("unified-scores.csv")
        temporary=output.with_suffix(".tmp")
        with temporary.open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        temporary.replace(output)
        manifest.with_name("unified-receipt.json").write_text(json.dumps(dict(manifest_sha256=sha(manifest),
                  output_sha256=sha(output),metrics=receipts),indent=2),encoding="utf8")


if __name__=="__main__":
    main()
