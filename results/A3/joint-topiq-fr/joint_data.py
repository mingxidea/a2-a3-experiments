"""Prepare frozen splits and DINOv2-derived joint labels for Style-TOPIQ-FR v2."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "new10-pipeline"))
import style_topiq as st

ROOT = st.ROOT
CKPT = ROOT / "work/models/sc/dinov2-base"
COCO = ROOT / "results/style-modeling-data/ratings/receiver-fit-coco.csv"
BICUBIC = Image.Resampling.BICUBIC
OVERLAP = {"Pop_Art", "Line", "Poly", "Oil_Painting", "Rick_Morty"}


def read_image(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def distortion(image, row, variant):
    seed = int(hashlib.sha256(f"{st.SEED}/{row['id']}/{variant}".encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    w, h = image.size
    method = (int(hashlib.sha256(row["id"].encode()).hexdigest()[:8],16) + variant) % 3
    if method == 0:
        scale = rng.uniform(.08, .18)
        return image.resize((round(w*scale), round(h*scale)), BICUBIC).resize((w,h), BICUBIC)
    if method == 1:
        area = rng.uniform(.35, .55)
        f = area**.5
        a,b = round(w*f),round(h*f)
        left = rng.choice([0,w-a])
        top = rng.choice([0,h-b])
        return image.crop((left,top,left+a,top+b)).resize((w,h), BICUBIC)
    mirror = ImageOps.mirror(image)
    dx = rng.uniform(.18,.45)*w*rng.choice((-1,1))
    dy = rng.uniform(.12,.35)*h*rng.choice((-1,1))
    return mirror.transform((w,h), Image.Transform.AFFINE, (1,rng.uniform(-.18,.18),dx,
                           rng.uniform(-.18,.18),1,dy), BICUBIC, fillcolor=(127,127,127))


def png_hash(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return hashlib.sha256(stream.getbuffer()).hexdigest()


class DINO:
    def __init__(self):
        self.processor = AutoImageProcessor.from_pretrained(CKPT, local_files_only=True)
        self.model = AutoModel.from_pretrained(CKPT, local_files_only=True).to(st.DEVICE).eval()

    @torch.inference_mode()
    def encode(self, images):
        data = self.processor(images=images, return_tensors="pt").to(st.DEVICE)
        result = self.model(**data).last_hidden_state[:, 0]
        return normalize(result.float(), dim=-1).cpu().numpy()


def batch_encode(dino, jobs, label):
    block = 16
    result = []
    for i in range(0,len(jobs),block):
        result.append(dino.encode([job() for job in jobs[i:i+block]]))
        if (i//block+1) % 30 == 0 or i+block >= len(jobs):
            print(label, min(len(jobs),i+block), len(jobs), flush=True)
    return np.concatenate(result)


def paired(rows, shift):
    perm = (np.arange(len(rows))+shift)%len(rows)
    assert all(rows[i]["group"]!=rows[j]["group"] and rows[i]["reference_sha256"]!=rows[j]["reference_sha256"]
               for i,j in enumerate(perm))
    return perm


def calibration_stats(values):
    return dict(n=len(values), mean=float(np.mean(values)), std=float(np.std(values)),
                min=float(np.min(values)), max=float(np.max(values)),
                p90=float(np.quantile(values,.90)), p95=float(np.quantile(values,.95)))


def content(x, calibration):
    lo,hi = calibration["tau_low"],calibration["tau_high"]
    return np.clip((x-lo)/(hi-lo),0,1)


def label_joint(style, c):
    return np.maximum(style,1e-6)**.6 * np.maximum(c,1e-6)**.4


def prepare_split(dino, rows, split, calibration, attempts):
    refs = {r["reference_sha256"]:r["reference_path"] for r in rows}
    for r in rows:
        assert st.sha(ROOT/r["target_path"])==r["target_sha256"]
    for h,p in refs.items():
        assert st.sha(ROOT/p)==h
    print("verified source bytes",split,len(rows),flush=True)
    targets=batch_encode(dino,[lambda r=r:read_image(ROOT/r["target_path"]) for r in rows],f"{split} DINO target")
    fs=batch_encode(dino,[lambda p=p:read_image(ROOT/p) for p in refs.values()],f"{split} DINO reference")
    fmap=dict(zip(refs,fs,strict=True))
    ref=np.stack([fmap[r["reference_sha256"]] for r in rows])
    matched=(targets*ref).sum(1)
    initial=paired(rows,12)
    mismatch=(targets*ref[initial]).sum(1)
    if calibration is None:
        calibration=dict(calibration_split="train_only",n=len(rows),matched=calibration_stats(matched),
                         mismatched=calibration_stats(mismatch),tau_low=float(np.quantile(mismatch,.95)),
                         tau_high=float(np.quantile(matched,.90)),negative_shift=12)
        assert calibration["tau_high"]>calibration["tau_low"]
        calibration["dinov2_sha256"]={p.name:st.sha(p) for p in sorted(CKPT.iterdir()) if p.is_file()}
    selected=np.full(len(rows),-1)
    best=np.full(len(rows),np.inf)
    degraded=np.zeros(len(rows))
    for variant in range(attempts):
        pending=np.flatnonzero(best>0)
        if not len(pending):
            break
        vec=batch_encode(dino,[lambda i=i:distortion(read_image(ROOT/rows[i]["reference_path"]),rows[i],variant)
                               for i in pending],f"{split} DINO degraded variant {variant}")
        sims=(targets[pending]*vec).sum(1)
        cs=content(sims,calibration)
        distances=np.maximum(np.maximum(.15-cs,cs-.65),0)
        improve=distances<best[pending]
        q=pending[improve]
        best[q]=distances[improve]
        selected[q]=variant
        degraded[q]=sims[improve]
        print(split,"degraded in band",int((best==0).sum()),"/",len(rows),flush=True)
    assert (selected>=0).all()
    return calibration,dict(rows=rows, target_dino=targets, ref_dino=ref, matched=matched,
                            negative=mismatch, negative_index=initial, degraded=degraded, variants=selected)


def audit_pairs(data, calibration, split):
    out=[]
    rows=data["rows"]
    for i,r in enumerate(rows):
        degraded=distortion(read_image(ROOT/r["reference_path"]),r,int(data["variants"][i]))
        wrong=rows[data["negative_index"][i]]
        out.append(dict(id=r["id"],group=r["group"],target_sha256=r["target_sha256"],
                        matched_ref_sha256=r["reference_sha256"],mismatched_ref_sha256=wrong["reference_sha256"],
                        mismatched_ref_id=wrong["id"],mismatched_ref_group=wrong["group"],
                        degraded_ref_png_sha256=png_hash(degraded),variant=int(data["variants"][i]),
                        matched_c=float(content(data["matched"][i],calibration)),
                        degraded_c=float(content(data["degraded"][i],calibration)),
                        mismatched_c=float(content(data["negative"][i],calibration))))
    st.dump_csv(HERE/f"{split}_pairs.csv",out)
    return dict(pairs=len(out),in_band=sum(.15<=r["degraded_c"]<=.65 for r in out),
                matched_above_degraded=sum(r["matched_c"]>r["degraded_c"] for r in out),
                mean_by_tier={k:float(np.mean([r[k] for r in out])) for k in ("matched_c","degraded_c","mismatched_c")})


def coco_check(dino, calibration):
    rows=[r for r in st.csv_rows(COCO) if r["style_id"] in OVERLAP]
    pairs={}
    for r in rows:
        for key,hash_key in (("image","sha256"),("reference","reference_sha256")):
            if r[key] not in pairs:
                assert st.sha(ROOT/r[key])==r[hash_key]
                pairs[r[key]]=r[hash_key]
    vectors=dict(zip(pairs,batch_encode(dino,[lambda path=path:read_image(ROOT/path) for path in pairs],"COCO check"),strict=True))
    o=[]
    for r in rows:
        c=float(content(vectors[r["image"]]@vectors[r["reference"]],calibration))
        o.append({**r,"calibrated_c":c})
    st.dump_csv(HERE/"coco_content_check.csv",o)
    grade={k:{"n":len(v),"mean":float(np.mean(v)) if v else None}
           for k in ("P","M","F") for v in [[r["calibrated_c"] for r in o if r["content"]==k]]}
    passed=all(d["n"] for d in grade.values()) and grade["P"]["mean"]>grade["M"]["mean"]>grade["F"]["mean"]
    return dict(grades=grade,strict_monotonic=bool(passed),used_for_tuning=False)


def dataset(splits):
    rows=st.split_rows(splits)
    kodak={st.sha(path) for path in (ROOT/"experiments/kodak_style_routes/full24/input/sources").glob("kodim*.png")}
    assert len(kodak)==24
    fingerprints={r[k] for r in st.csv_rows(st.OMNI/"image-index.csv") for k in ("target_sha256","reference_sha256")}
    assert not kodak & fingerprints
    return {s:sorted(rs,key=lambda r:(r["group"],r["id"])) for s,rs in rows.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts",type=int,default=6)
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    data=dataset(("train","dev"))
    dino=DINO()
    c,t=prepare_split(dino,data["train"],"train",None,args.attempts)
    st.dump_json(HERE/"content_calibration.json",c)
    c["external_coco"]=coco_check(dino,c)
    c["degraded_coverage_train"]=audit_pairs(t,c,"train")
    c,d=prepare_split(dino,data["dev"],"dev",c,args.attempts)
    c["degraded_coverage_dev"]=audit_pairs(d,c,"dev")
    st.dump_json(HERE/"content_calibration.json",c)
    st.dump_json(HERE/"pair_receipt.json",dict(train_sha256=st.sha(HERE/"train_pairs.csv"),
                 dev_sha256=st.sha(HERE/"dev_pairs.csv"),
                 calibration_sha256=st.sha(HERE/"content_calibration.json"), test_opened=False,
                 cross_split_hashes=0,kodak_hash_overlap=0))
    # Small embeddings that support dynamic within-train negatives.
    np.savez_compressed(HERE/"train_dino_features.npz",target=t["target_dino"].astype("float16"),
                        reference=t["ref_dino"].astype("float16"))


if __name__=="__main__":
    main()
