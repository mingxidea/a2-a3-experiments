"""Build the two A2 codec comparisons from real streams and hash-bound scores."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
from functools import lru_cache
from statistics import mean
from collections import defaultdict, Counter
from html import escape
import sys

from PIL import Image
import numpy as np
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
A2 = ROOT / "results/A2"
OUT = ROOT / "results/A2-codec-demo"
OUT.mkdir(exist_ok=True)
DEMO = {(s,t) for s in ("kodim03","kodim13","kodim23") for t in ("Line","Pop_Art","Pixel")}
METRICS = ["psnr_db","ssim","ms_ssim","liqe","qualiclip","qrealign"]


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(p, rows):
    with p.open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=None)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p):
    return p.relative_to(ROOT).as_posix()


def url(p):
    return os.path.relpath(ROOT/p,OUT).replace(os.sep,"/")


def nearest(options,b):
    return min(options,key=lambda r:(abs(float(r["bpp"])-b),float(r["bpp"])))


@lru_cache(maxsize=None)
def fr(image,ref):
    import torch
    from pytorch_msssim import ms_ssim
    torch.set_num_threads(2)
    with Image.open(image) as a, Image.open(ref) as b:
        x,y=[np.asarray(z.convert("RGB")) for z in (a,b)]
    assert x.shape == y.shape
    mse=np.mean((x.astype(float)-y)**2)
    ts=[torch.from_numpy(z.copy()).permute(2,0,1)[None].float() for z in (x,y)]
    return {"psnr_db":10*math.log10(255**2/mse) if mse else math.inf,
            "ssim":float(structural_similarity(x,y,channel_axis=-1,data_range=255,gaussian_weights=True,use_sample_covariance=False)),
            "ms_ssim":ms_ssim(*ts,data_range=255).item()}


def metrics(row):
    result={k:float(row[k]) for k in METRICS}
    assert all(math.isfinite(v) for v in result.values())
    return result


def main():
    raw=read(A2/"per-image.csv")
    assert len(raw)==len({(r['source'],r['style']) for r in raw})==528
    old=defaultdict(list)
    for row in read(ROOT/"results/codec-demo/逐图评价.csv"):
        if row["group"]=="decoded" and row["case"].startswith("Kodak_"):
            old[row['case'].split('_')[1],row["method"]].append(row)
    method_dirs={"VVC":"vvc","bmshj2018-hyperprior":"compressai_run"}
    new=defaultdict(list)
    source_only="--source-only" in sys.argv
    if not source_only:
        for method,folder in method_dirs.items():
            for row in read(EXP/folder/"scores.csv"):
                new[row['source'],row['style'],method].append(row)
        nr={r['sha256']:r for r in read(EXP/"nr/scores.csv")}
    published=[]
    def append(r,budget,target,method,setting,image,stream,expected,ref,values,task):
        n=(ROOT/stream).stat().st_size
        with Image.open(ROOT/image) as pic:
            w,h=pic.size
        bpp=8*n/(w*h)
        assert math.isclose(bpp,float(expected),abs_tol=1e-7)
        published.append(dict(source=r['source'],style=r['style'],budget=budget,target_bpp=target,
            task=task,method=method,setting=setting,bytes=n,bpp=bpp,delta_percent=100*(bpp/target-1),
            within_5pct=int(abs(bpp/target-1)<=.05),image=image,image_sha256=digest(ROOT/image),
            stream=stream,stream_sha256=digest(ROOT/stream),reference=ref,**values))
    for r in raw:
        s,t=r["source"],r["style"]
        original=f"experiments/kodak_style_routes/full24/input/sources/{s}.png"
        target=f"results/A2/outputs/{s}/{t}.png"
        assert digest(ROOT/target)==r['output_sha256']
        for budget,ext in [('installed','installed'),('first_use','first-use')]:
            b=float(r[budget+'_bpp'])
            append(r,budget,b,'A2','native',target,f'results/A2/streams/{s}/{t}.{ext}.bin',b,original,metrics(r),'generation')
            for method in method_dirs:
                x=nearest(old[s,method],b)
                assert digest(ROOT/x['reference'])==digest(ROOT/original) and digest(ROOT/x['image'])==x['sha256']
                assert digest(ROOT/x['stream'])==json.loads((ROOT/x['stream']).with_suffix('.json').read_bytes())['sha256']
                append(r,budget,b,method,x['setting'],x['image'],x['stream'],x['bpp'],original,metrics(x),'photo')
                if not source_only and (s,t) in DEMO:
                    y=nearest(new[s,t,method],b)
                    measured=nr[digest(ROOT/y['image'])]
                    values={**fr(ROOT/y['image'],ROOT/target),**{k:float(measured[k]) for k in METRICS[3:]}}
                    append(r,budget,b,method,y['setting'],y['image'],y['stream'],y['bpp'],target,values,'edition')
    groups=defaultdict(list)
    for row in published:
        groups[row['task'],row['budget'],row['method']].append(row)
    summary=[]
    for (task,budget,method),rows in groups.items():
        summary.append(dict(task=task,budget=budget,method=method,pairs=len(rows),
            sources=len({r["source"] for r in rows}),unique_images=len({r['image_sha256'] for r in rows}),
            matched=sum(r['within_5pct'] for r in rows),**{k:mean(r[k] for r in rows) for k in ['bpp','target_bpp',*METRICS]}))
    save(OUT/'measurements.csv',published)
    save(OUT/'summary.csv',summary)
    cells=defaultdict(dict)
    for r in published:
        key=r['source']+' / '+r['style']
        cell=cells[key]
        cell['original']=url(f"experiments/kodak_style_routes/full24/input/sources/{r['source']}.png")
        cell.setdefault(r['budget'],{}).setdefault(r['task'],{})[r['method']]={
            k:(url(r[k]) if k in ('image','stream') else r[k]) for k in ('image','stream','bpp','bytes','setting','within_5pct',*METRICS)}
    template=(EXP/'gallery.html').read_text(encoding='utf-8')
    (OUT/'index.html').write_text(template.replace('__DATA__',json.dumps(cells,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')
    print('rows',len(published),'groups',len(summary),'cells',len(cells))

if __name__=="__main__":
    main()
