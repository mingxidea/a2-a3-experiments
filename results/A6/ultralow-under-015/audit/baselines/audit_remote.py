"""Read-only verification against the files used by the A6 scoring run."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

from PIL import Image

BASE = Path("/root/a6/baselines")
REPO = Path("/root/repo")
LIMITS = (.005,.0075,.010)
SOURCES = {f"kodim{i:02}" for i in range(1,25)}
CAS = struct.Struct(">4sBBHHHHHHII")
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def sha(data): return hashlib.sha256(data).hexdigest()
def identity(r): return (r["source"],r["base_codec"],r["setting"])
def physical(r): return tuple(r[k] for k in ("source","base_codec","reference_sha256","bitstream_sha256","sha256"))
rows = read(BASE/"baselines_ultralow_scored.csv")
inputs = {r["id"]:r for r in read(BASE/"baseline_inputs.csv")}
out = {r["id"]:r for r in read(BASE/"baseline_a5.csv")}
assert len(rows)==len(inputs)==len(out)==len({identity(r) for r in rows})==528
assert len({physical(r) for r in rows})==528
a5base=REPO/"results/A2-codec-demo/baselines-resampled-kodak24"
archive=read(a5base/"measurements_resampled_kodak24.csv")+read(a5base/"measurements_native_kodak24_under_024.csv")+read(REPO/"results/A5/kodak24-pareto-8rate/extension_scored.csv")
assert len(archive)==1073
phys=collections.defaultdict(list)
for r in archive: phys[physical(r)].append(r["setting"])
aliases=collections.Counter()
cache={}
audit=[]
by=collections.defaultdict(list)
metric_diff=0
for r in rows:
    source,model,setting=identity(r)
    branch="vtm" if model=="vtm_yuv444" else "learned"
    base=BASE/branch
    pair_id=f"{branch}|{model}|{setting}|{source}"
    assert Path(inputs[pair_id]["image"])==(base/r["image"]).resolve()
    ref=Path(inputs[pair_id]["reference"])
    assert ref.name==source+".png"
    image=(base/r["image"]).resolve()
    stream=(base/r["stream"]).resolve() if r["stream"] else image.with_suffix(".bin")
    assert stream.is_relative_to(base) and image.is_relative_to(base)
    raw=stream.read_bytes()
    for p,field in ((stream,"bitstream_sha256"),(image,"sha256"),(ref,"reference_sha256")):
        if p not in cache:cache[p]=sha(raw if p==stream else p.read_bytes())
        assert cache[p]==r[field],p
    with Image.open(image) as im,Image.open(ref) as orig:
        assert im.size==orig.size==(int(r["width"]),int(r["height"])) and math.prod(im.size)==393216
        im.load()
        W,H=im.size
    assert len(raw)==int(r["bitstream_bytes"])
    bpp=len(raw)*8/(W*H)
    assert bpp==float(r["bpp"])
    if model=="vtm_yuv444":
        cw,ch=int(r["encoded_width"]),int(r["encoded_height"])
        assert struct.unpack_from("<HH",raw)==(W,H) and int(r["container_header_bytes"])==4
        assert int(r["vtm_payload_bytes"])==len(raw)-4 and raw[4:].startswith((b"\0\0\1",b"\0\0\0\1"))
    else:
        magic,cid,q,w,h,cw,ch,sy,sx,yl,zl=CAS.unpack_from(raw)
        assert (magic,cid,q,w,h,cw,ch)==(b"CAS1",{"mbt2018":1,"cheng2020-anchor":2}[model],int(r["quality"]),W,H,int(r["coded_width"]),int(r["coded_height"]))
        assert len(raw)==CAS.size+yl+zl and min(sy,sx,yl,zl)>0
        assert (int(r["padded_width"]),int(r["padded_height"]))==((cw+63)//64*64,(ch+63)//64*64)
    fam=r["family"]
    assert sorted((cw,ch))=={"u128":[64,128],"u96":[64,96],"u64":[64,64],"u48":[48,48]}[fam]
    assert (W>H)==(cw>ch) if cw!=ch else True
    for metric in ("dino_cls","dino_mix","dino_patch4x4_mean","dino_patch_p20","liqe_cpu","official_topiq_nr_cpu"):
        assert float(r[metric])==float(out[pair_id][metric]) and math.isfinite(float(r[metric]))
    assert math.isfinite(float(r["lpips_cpu"]))
    idx=physical(r)
    old=phys.get(idx,[])
    for name in old:aliases[(model,setting,name)]+=1
    err=abs(float(r["dino_mix"])-(.5*float(r["dino_cls"])+.35*float(r["dino_patch4x4_mean"])+.15*float(r["dino_patch_p20"])))
    metric_diff=max(metric_diff,err)
    record=dict(source=source,codec=model,setting=setting,stream=str(stream),image=str(image),reference=str(ref),encoded_width=cw,encoded_height=ch,bytes=len(raw),bpp=bpp,
          sha256=r["sha256"],bitstream_sha256=r["bitstream_sha256"],reference_sha256=r["reference_sha256"],a5_alias="|".join(old))
    audit.append(record)
    by[(model,setting)].append(r)
assert metric_diff<2e-6
settings=[]
for (model,setting),g in sorted(by.items()):
    assert len(g)==24 and {r["source"] for r in g}==SOURCES
    v=[float(r["bpp"]) for r in g]
    settings.append(dict(codec=model,setting=setting,n=24,bpp_min=min(v),bpp_max=max(v),bpp_mean=sum(v)/24,
        n_at_005=sum(x<=LIMITS[0] for x in v),n_at_0075=sum(x<=LIMITS[1] for x in v),n_at_010=sum(x<=LIMITS[2] for x in v),
        **{m:sum(float(r[m]) for r in g)/24 for m in ("dino_mix","lpips_cpu","liqe_cpu","official_topiq_nr_cpu")}))
assert len(settings)==22

pair_lpips=json.loads((BASE/"baseline_lpips.csv").read_bytes())["lpips"]
lpips_by_id=dict(zip(inputs,pair_lpips,strict=True))
for r in rows:
    branch="vtm" if r["base_codec"]=="vtm_yuv444" else "learned"
    ident=f"{branch}|{r['base_codec']}|{r['setting']}|{r['source']}"
    assert lpips_by_id[ident]==float(r["lpips_cpu"])
    assert out[ident]["image_sha256"]==r["sha256"] and out[ident]["reference_sha256"]==r["reference_sha256"]
a5 = REPO/"results/A5/kodak24-pareto-8rate"
scores={physical(row):row for row in read(a5/"extension_scored.csv")}
vectors={(r["source"],r["codec"],r["setting"]):r for f in a5.glob("extension*_dino.csv") for r in read(f)}
max_abs={}
for r in rows:
    if physical(r) not in scores:continue
    prev=scores[physical(r)]
    old_vec=vectors[prev["source"],prev["codec"],prev["setting"]]
    for col, old_value in (("dino_mix",old_vec["dino_mix"]),("lpips_cpu",prev["lpips"]),("official_topiq_nr_cpu",prev["topiq_nr"]),("liqe_cpu",prev["liqe"])):
        max_abs[col]=max(max_abs.get(col,0.),abs(float(r[col])-float(old_value)))

print(json.dumps({"rows":audit,"settings":settings,"a5_repeat_max_abs":max_abs,"aliases":[[*k,n] for k,n in aliases.items()],"verified_files":len(cache),
 "dino_mix_max_recomputed_error":metric_diff,"unique_physical_combined":len(set(phys)|{physical(r) for r in rows}),"a5_unique":len(phys)}))
