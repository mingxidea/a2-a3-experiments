"""Verify returned assets and incrementally measure metrics using isolated workers."""
import csv
import base64
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import struct
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import zlib
import numpy as np

HERE=Path(__file__).resolve().parent
A3=HERE.parent
ROOT=A3.parents[1]
sys.path[:0]=[str(A3/"strong-nine"),str(ROOT),str(ROOT/"results/A2")]
from score import build
from style_condition.phase2_packet import read_packet
import wire
METRICS=("liqe","qualiclip","qrealign","clip","csd","lpips","fr")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def dump(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=p.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)

def objects(phase):
    base=HERE/phase
    specs=json.loads((base/"rows.json").read_bytes())
    result=[]
    approved={}
    ans=None
    for r in specs:
        src,style,key,tag=(r[x] for x in ("source","style","key","tag"))
        image=base/f"out/{key}/{style}.png"
        ref=ROOT/f"results/A2/outputs/{src}/{style}.json"
        old=json.loads(ref.read_bytes())
        receipt=json.loads(image.with_suffix(".json").read_bytes())
        assert sha(image)==receipt["output_sha256"]
        assert all(receipt[k]==old[k] for k in ("width","height","seed","cfg","denoise_steps","native_cfg","positive_prompt",
            "negative_prompt","style_gain","content_gain","style_sha256","sampler","layers","code_sha256","merge"))
        assert receipt["source_id"]==key and receipt["style_id"]==style
        assert receipt["runtime"]["shared_model"]==old["runtime"]["shared_model"]
        stream=HERE/r["stream"]
        assert sha(stream)==r["stream_sha256"] and r["installed_bytes"]==stream.stat().st_size
        assert r["bpp"]==8*r["installed_bytes"]/(r["width"]*r["height"])
        (ct,body),(st,req)=wire.unpack(stream)
        assert (ct,st)==(1,3) and wire.STYLES[req[0]]==style and hashlib.sha256(body[:-32]).digest()==body[-32:]
        end=6+struct.unpack_from("<H",body,4)[0]
        wire_meta=json.loads(body[6:end])
        payload=body[end:-32]
        if phase in ("phase2","upper"):
            assert body[:4]==b"A3R1"
            if ans is None:
                ext=Path("M:/风格建模备份-20261119-1639/work/a2-codec-deps/compressai-1.2.8/compressai")
                filename=next(ext.glob("ans.*.pyd"))
                spec=importlib.util.spec_from_file_location("ans",filename)
                ans=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(ans)
            cdf=np.frombuffer(zlib.decompress(base64.b64decode(wire_meta["cdf_u32_zlib"])),dtype="<u4").tolist()
            codes=np.asarray(ans.RansDecoder().decode_with_indexes(payload,[0]*wire_meta["size"],
                             [cdf],[len(cdf)],[wire_meta["offset"]]))
            rd_root=HERE/("rd-upper" if phase=="upper" else "rd-fit")
            independent_expected=np.load(rd_root/f"{src}-{tag}/reference.npy")
        else:
            assert body[:4]==b"A3Z1"
            codes=np.frombuffer(zlib.decompress(payload),dtype="i1")
            source_vector=(np.load(HERE/f"fits/{src}-{r['k']}.npy") if phase=="phase1"
                           else read_packet(ROOT/f"experiments/kodak_style_routes/full24/input/content/{src}.vup")[1])
            limit=2**(wire_meta["bits"]-1)-1
            independent_expected=(np.rint(source_vector.astype("float64")/wire_meta["scale"]).clip(-limit,limit)
                                  *wire_meta["scale"]).astype("<f4")
        recovered=(codes.astype("float64")*wire_meta["scale"]).astype("<f4")
        assert np.array_equal(recovered,independent_expected) and sha_bytes(recovered.tobytes())==r["theta_sha256"]
        with ZipFile(image.with_suffix(".zip")) as z, TemporaryDirectory() as tmp:
            local=Path(tmp)/"content.vup"
            local.write_bytes(z.read("content.vup"))
            assert sha(local)==receipt["content_sha256"]
            header,vec,_=read_packet(local)
            assert sha_bytes(vec.astype("<f4").tobytes())==r["theta_sha256"] and r["max_abs_error"]==0
            assert header["size"]==r["k"] and header["caption"]==r["caption"]
        settings=dict(phase="phase2" if phase=="upper" else phase,tag=tag,k=r["k"])
        bits=2 if tag=="T075" else "" if phase in ("phase2","upper") else int(tag.rsplit("Q",1)[1])
        if phase in ("phase2","upper"):
            tr=json.loads((rd_root/f"{src}-{tag}/training.json").read_bytes())
            settings.update(lambda_rate=tr["lambda_rate"],target_bpp=tr["target"],selected_step=tr["selected_step"])
        row=dict(cohort="expanded" if phase=="phase0" else "fixed12",source=src,style=style,bits=bits,
            installed_bytes=r["installed_bytes"],bpp=r["bpp"],first_use_bpp=r["first_use_bpp"],
            image=image.relative_to(ROOT).as_posix(),sha256=receipt["output_sha256"],
            stream=stream.relative_to(ROOT).as_posix(),stream_sha256=r["stream_sha256"],max_abs_error=0,**settings)
        result.append(row)
        if phase=="phase0":
            approved[src,style]=old
    if phase=="phase0":
        originals=read(HERE/"initial-30.csv")
        known={(r["source"],r["style"]) for r in originals}
        rates={(r["source"],r["style"]):r for r in read(ROOT/"results/A2/per-image.csv")}
        for (src,style),old in approved.items():
            if (src,style) in known:
                continue
            r=rates[src,style]
            path=ROOT/f"results/A2/streams/{src}/{style}.installed.bin"
            image=ROOT/f"results/A2/outputs/{src}/{style}.png"
            assert sha(image)==r["output_sha256"]==old["output_sha256"] and path.stat().st_size==int(r["installed_bytes"])
            result.append(dict(cohort="expanded",source=src,style=style,bits=8,
                installed_bytes=int(r["installed_bytes"]),bpp=float(r["installed_bpp"]),first_use_bpp=float(r["first_use_bpp"]),
                image=image.relative_to(ROOT).as_posix(),sha256=sha(image),stream=path.relative_to(ROOT).as_posix(),
                stream_sha256=sha(path),phase=phase,tag="Q8",k=32768))
    return result

def sha_bytes(x):
    return hashlib.sha256(x).hexdigest()

def update_log():
    path=A3/"verification.log"
    marker="\n# Additional phases\n"
    original=path.read_text(encoding="utf8").split(marker)[0].rstrip()
    lines=[]
    for phase,target in (("phase0","a3-points.csv"),("phase1","phase1_dim_scan_summary.csv"),
                         ("phase2","phase2_rd_curve.csv"),("upper","phase2_rd_curve.csv")):
        if not (A3/target).exists():
            continue
        if phase=="upper" and not (HERE/"phase2-initial.csv").exists():
            continue
        rows=json.loads((HERE/phase/"rows.json").read_bytes())
        lines.append(f"{phase} new_cloud_images={len(rows)} exact_binary_decodes={len(rows)} "
                     f"max_abs_error={max(r['max_abs_error'] for r in rows)} "
                     f"distinct_source_style={len({(r['source'],r['style']) for r in rows})} "
                     f"csv_sha256={sha(A3/target)}")
        latest={}
        for event in (HERE/phase/"processes.jsonl").read_text().splitlines():
            event=json.loads(event)
            if event["new_images"]:
                latest[event["metric"]]=event
        nr=[latest[m] for m in ("liqe","qualiclip","qrealign")]
        assert len({r["pid"] for r in nr})==3
        lines.extend(json.dumps(e) for e in nr)
    if (A3/"phase1_dim_scan_summary.csv").exists():
        for k in (8192,4096):
            stage=HERE/f"fits/sender-{k}"
            runtime=json.loads((stage/"runtime.json").read_bytes())
            config=runtime["settings"]
            fits=[json.loads(line) for line in (stage/"sender.jsonl").read_text().splitlines()]
            assert len(fits)==3 and config["rank"]==1 and config["updates"]==200 and config["lr"]==.015
            assert all(len(row["losses"])==200 and row["adapter_targets"]==240 for row in fits)
            lines.append(f"stage1 k={k} fits=3 real_updates_each=200 identity={runtime['identity']}")
    if (A3/"phase2_rd_curve.csv").exists():
        for p in sorted([*(HERE/"rd-fit").glob("*/training.json"),*(HERE/"rd-upper").glob("*/training.json")]):
            t=json.loads(p.read_bytes())
            assert len(t["history"])==t["steps"]==40 and all(math.isfinite(r["total"]) for r in t["history"])
            assert all(abs(r["total"]-r["velocity"]-t["lambda_rate"]*r["estimated_bpp"])<1e-5 for r in t["history"])
            lines.append(f"RD {p.parent.parent.name}/{p.parent.name} lambda={t['lambda_rate']} steps=40 selected={t['selected_step']} "
                         f"actual_bpp={t['measured_bpp']}")
    path.write_text(original+marker+"\n".join(lines)+"\n",encoding="utf8")

def worker(phase,metric):
    base=HERE/phase
    rows=json.loads((base/"inventory.json").read_bytes())
    dest=base/f"scores-{metric}.json"
    cache=json.loads(dest.read_bytes()) if dest.exists() else {}
    model=None
    n=0
    for r in rows:
        key=r["source"]+"/"+r["style"]+"/"+r["sha256"]
        if key not in cache:
            model=model or build(metric)
            original=ROOT/f"experiments/kodak_style_routes/full24/input/sources/{r['source']}.png"
            cache[key]=model(ROOT/r["image"],original,r["style"])
            assert all(math.isfinite(v) for v in cache[key].values())
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            tmp.replace(dest)
            n+=1
    with (base/"processes.jsonl").open("a") as f:
        print(json.dumps(dict(metric=metric,pid=os.getpid(),new_images=n,total=len(cache))),file=f)

def evaluate(phase):
    base=HERE/phase
    rows=objects(phase)
    (base/"inventory.json").write_text(json.dumps(rows))
    for m in METRICS:
        with (base/f"{m}.log").open("wb") as log:
            subprocess.run([sys.executable,__file__,phase,m],stdout=log,stderr=log,check=True)
        cache=json.loads((base/f"scores-{m}.json").read_bytes())
        for r in rows:
            r.update(cache[r["source"]+"/"+r["style"]+"/"+r["sha256"]])
    if phase=="phase0":
        orig=[dict(r,phase=phase,tag="Q"+r["bits"],k=32768) for r in read(HERE/"initial-30.csv")]
        rows=orig+rows
        assert len(rows)==95 and len({(r["source"],r["style"],r["tag"]) for r in rows})==95
        dump(A3/"a3-points.csv",rows)
        dump(A3/"strong-nine/a3-points.csv",rows)
    elif phase=="upper":
        first=read(A3/"phase2_rd_curve.csv")
        assert len(rows)==12 and all(r["bpp"]>=.16 for r in rows)
        if not (HERE/"phase2-initial.csv").exists():
            dump(HERE/"phase2-initial.csv",first)
        merged=[r for r in first if r["tag"]!="R160"]+rows
        assert len(merged)==48
        dump(A3/"phase2_rd_curve.csv",merged)
    else:
        assert len(rows)==48 and len({(r["source"],r["style"],r["tag"]) for r in rows})==48
        dump(A3/("phase1_dim_scan_summary.csv" if phase=="phase1" else "phase2_rd_curve.csv"),rows)
    update_log()
    print(phase,len(rows),"complete",flush=True)

if __name__=="__main__":
    if len(sys.argv)==3:
        worker(*sys.argv[1:])
    else:
        evaluate(sys.argv[1])
