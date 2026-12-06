"""Reproduce the frozen LIQE worker on old Kodak controls, then score all eight rates on CPU."""
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.stats import spearmanr

from fill_official_topiq import (FIELDS, INVENTORY_SHA, OLD, POINTS_SHA, SOURCES, checked,
                                digest, read_tables, save_csv, write_atomic)

RECEIPT = "results/A3/kodak24-new10/evaluation/scores/liqe.receipt.json"
RECEIPT_SHA = "fbfc238e54818a72b1a9f832b1c972604effc5fe3c3b60bae10eb8a2d5a7e1f7"
PROTOCOL = "0a8f58a56d87ce95a7ead8776e4755772b17c995a200c3247dffdb6503e72203"
WEIGHTS = {
    "liqe_koniq.pt":"404c1a20ccfa75658b01f6a36ae0cc004b0a0ca8f950f5335b9e9f6d9bf186a3",
    "ViT-B-32.pt":"40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
}
URLS = {
    "liqe_koniq.pt":"https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/liqe_koniq.pt",
    "ViT-B-32.pt":"https://openaipublic.azureedge.net/clip/models/" + WEIGHTS["ViT-B-32.pt"] + "/ViT-B-32.pt",
}
CONTROL_ROSTER = (("kodim01","Vector"),("kodim04","Ghibli"),("kodim12","Origami"),("kodim22","Oil_Painting"))
STRICT = 1e-4
MAX_OLD_ERROR = .02  # 0.5% of the full 1–5 rating span.
MIN_OLD_SPEARMAN = .995


def weight_names(raw):
    return {k.replace("\\","/").rsplit("/",1)[-1]:v for k,v in raw.items()}


def prepare(root, repo, weights):
    for name,pinned in SOURCES.items():
        dst=root/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(checked(repo/name,pinned),dst)
    liqe=root/"work/kodak-nr/liqe"
    for name,sub in (("liqe_koniq.pt","weights"),("ViT-B-32.pt","torch/hub/clip")):
        dest=liqe/sub/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(checked(weights/name,WEIGHTS[name]))
    (liqe/"torch/hub/pyiqa").mkdir(parents=True,exist_ok=True)
    return liqe


def safe_path(root, relative):
    path=(root/relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Image path outside its released root: {path}")
    return path


def inventory(args, rows, old):
    refs={r["source"]:(r["reference"],r["reference_sha256"]) for r in rows if r["tag"] not in OLD}
    plan=[]
    for r in rows:
        k=r["id"]
        if k != f"{r['source']}-{r['tag']}/{r['style']}" or refs[r["source"]][1]!=r["reference_sha256"]:
            raise ValueError(f"ID or original reference differs: {k}")
        prior=r["tag"] in OLD
        image=safe_path(args.old_assets or args.repo,old[k]["image"]) if prior else safe_path(args.new_assets,r["image"])
        if prior and not 1<=float(old[k]["liqe"])<=5:
            raise ValueError(f"Historical LIQE score outside [1, 5]: {k}")
        plan.append(dict(id=k,style=r["style"],image=str(image),reference=str(safe_path(args.new_assets,refs[r["source"]][0])),
                         image_sha256=r["image_sha256"],reference_sha256=r["reference_sha256"]))
    if len(refs)!=24 or len({r["image_sha256"] for r in plan})!=1920:
        raise ValueError("Expected 24 source images and 1920 distinct generated images")
    return plan


def worker(plan, kind, stage, workspace, env):
    workspace.mkdir(parents=True,exist_ok=True)
    manifest=stage/f"{kind}.json"
    manifest.write_text(json.dumps(plan,ensure_ascii=False),"utf-8")
    script=stage/"results/A3/rd-k32768/score.py"
    subprocess.run([sys.executable,"-B",str(script),"--worker","liqe","--input",str(manifest),
                    "--workspace",str(workspace),"--torch-hub",env["TORCH_HOME"]+"/hub"],env=env,check=True)
    folder=workspace/"scores"
    receipt=json.loads((folder/"liqe.receipt.json").read_bytes())
    values=json.loads((folder/"liqe.current.json").read_bytes())
    if not (receipt["metric"]=="liqe" and receipt["protocol"]==PROTOCOL and receipt["missing"]==0
            and receipt["applicable"]==receipt["scored"]==len(values)==len(plan)
            and receipt["cache_hits"]+receipt["inferences"]==len(plan)
            and receipt["inventory_sha256"]==digest(manifest) and weight_names(receipt["weights_sha256"])==WEIGHTS):
        raise ValueError(f"Historical worker returned a different protocol or inventory for {kind}")
    by_id={r["id"]:float(v["liqe"]) for r,v in zip(plan,values,strict=True)}
    if len(by_id)!=len(plan) or not all(1<=v<=5 for v in by_id.values()):
        raise ValueError("Returned invalid or duplicate LIQE scores")
    return by_id,{k:v for k,v in receipt.items() if k not in ("pid","weights_sha256")}


def agreement(scores, old):
    previous=np.array([float(old[k]["liqe"]) for k in scores])
    current=np.array(list(scores.values()))
    errors=np.abs(current-previous)
    return dict(n=len(scores),mean_signed=float((current-previous).mean()),mean_absolute=float(errors.mean()),
                median_absolute=float(np.median(errors)),p95_absolute=float(np.percentile(errors,95)),
                max_absolute=float(errors.max()),rmse=float(np.sqrt(np.mean(errors**2))),
                spearman=float(spearmanr(previous,current).statistic),within_1e_4=int((errors<=STRICT).sum()))


def passes(stats):
    return stats["max_absolute"]<=MAX_OLD_ERROR and stats["spearman"]>=MIN_OLD_SPEARMAN


def run(args):
    if args.output.resolve()==args.cache.resolve():
        raise ValueError("Use separate output and resumable cache directories")
    rows,old=read_tables(args)
    old_receipt=json.loads(checked(args.repo/RECEIPT,RECEIPT_SHA).read_bytes())
    if not (old_receipt["protocol"]==PROTOCOL and old_receipt["scored"]==960 and
            weight_names(old_receipt["weights_sha256"])==WEIGHTS):
        raise ValueError("Unexpected original LIQE protocol")
    plan=inventory(args,rows,old)
    control_ids={f"{source}-{tag}/{style}" for tag in OLD for source,style in CONTROL_ROSTER}
    start=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="a4-liqe-score-") as folder:
        stage=Path(folder)
        liqe=prepare(stage,args.repo,args.weights)
        env=dict(os.environ,CODEC_PROJECT_ROOT=str(stage),TORCH_HOME=str(liqe/"torch"),CUDA_VISIBLE_DEVICES="-1",
                 HIP_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="2",
                 OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",USE_TF="0")
        probe="import torch; assert not torch.cuda.is_available(); print(torch.__version__)"
        subprocess.run([sys.executable,"-B","-c",probe],env=env,check=True)
        clips=Path(importlib.util.find_spec("clip").origin).parent
        pyiqa=Path(importlib.util.find_spec("pyiqa").origin).parent
        runtime=dict(machine=platform.machine(),system=platform.platform(),python=platform.python_version(),device="cpu",
                     threads=2,packages={k:importlib.metadata.version(k) for k in
                                        ("torch","torchvision","pyiqa","openai-clip","setuptools","timm","numpy","scipy","Pillow")},
                     implementation_sha256={f.name:digest(f) for f in (pyiqa/"archs/liqe_arch.py",
                         pyiqa/"archs/clip_model.py",clips/"clip.py",clips/"simple_tokenizer.py",clips/"bpe_simple_vocab_16e6.txt.gz")})
        controls,control_receipt=worker([r for r in plan if r["id"] in control_ids],"controls",stage,stage/"fresh",env)
        check=agreement(controls,old)
        print(f"Fresh old-image controls: {len(controls)}, max absolute delta {check['max_absolute']:.9g}, "
              f"Spearman {check['spearman']:.8f}",flush=True)
        if len(controls)!=len(control_ids) or control_receipt["inferences"]!=len(controls) or not passes(check):
            raise ValueError(f"New/old LIQE calibration exceeded the prespecified compatibility checks: {check}")
        save_csv(args.output/"liqe_controls.csv",[
            dict(id=k,image_sha256=old[k]["image_sha256"],reference_sha256=old[k]["reference_sha256"],
                 historical_liqe=float(old[k]["liqe"]),liqe_cpu=v,difference=v-float(old[k]["liqe"]))
            for k,v in controls.items()])
        text_cache=liqe/"torch/hub/pyiqa/liqe_text_feat.pt"
        text_sha=digest(text_cache)
        key=hashlib.sha256(json.dumps([runtime,PROTOCOL,text_sha],sort_keys=True).encode()).hexdigest()
        cache=args.cache/key
        cache.mkdir(parents=True,exist_ok=True)
        with (cache/".lock").open("ab") as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            all_scores,receipt=worker(plan,"all_eight",stage,cache,env)
    if any(not math.isclose(all_scores[k],v,rel_tol=0,abs_tol=1e-6) for k,v in controls.items()):
        raise ValueError("Fresh historical controls differ from eight-rate CPU replay")
    comparisons={k:v for k,v in all_scores.items() if k in old}
    stats=agreement(comparisons,old)
    if len(comparisons)!=960 or not passes(stats):
        raise ValueError(f"Full historical verification exceeded the prespecified checks: {stats}")
    output=args.output/"liqe_eight_rates.csv"
    scores=[{**{k:r[k] for k in FIELDS},"liqe_cpu":all_scores[r["id"]],
             "historical_liqe":float(old[r["id"]]["liqe"]) if r["id"] in old else None,
             "cpu_minus_historical":all_scores[r["id"]]-float(old[r["id"]]["liqe"]) if r["id"] in old else None} for r in rows]
    save_csv(output,scores)
    provenance=dict(metric="LIQE KonIQ, higher is better (1 to 5)",runtime=runtime,worker_revision="cf686308fca429bbd9e042c56f3af7f981dcfe65",
                    worker_source_sha256=SOURCES,weights_sha256=WEIGHTS,public_sources=URLS,historical_receipt_sha256=RECEIPT_SHA,
                    historical_protocol=PROTOCOL,inventory_sha256=INVENTORY_SHA,historical_table_sha256=POINTS_SHA,
                    controls=check,control_worker=control_receipt,full_worker=receipt,full_historical_agreement=stats,
                    acceptance=dict(max_absolute_error=MAX_OLD_ERROR,minimum_spearman=MIN_OLD_SPEARMAN,strict_tolerance=STRICT),
                    text_features_sha256=text_sha,number_images=len(scores),unique_sources=24,unique_styles=10,
                    new_image_count=len(scores)-len(comparisons),mean_liqe_by_rate={k:float(np.mean([r["liqe_cpu"] for r in scores if r["tag"]==k]))
                                         for k in sorted({r["tag"] for r in rows})},
                    sha256={f.name:digest(f) for f in (output,args.output/"liqe_controls.csv",Path(__file__))},
                    elapsed_seconds=time.monotonic()-start)
    write_atomic(args.output/"liqe_receipt.json",json.dumps(provenance,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    print(f"Verified {len(scores)} CPU scores and {len(comparisons)} historical scores",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("repo","inventory","new-assets","weights","output","cache","old-assets"):
        parser.add_argument("--"+flag,required=flag!="old-assets",type=Path)
    args=parser.parse_args()
    for key in ("repo","inventory","new_assets","old_assets","weights","output","cache"):
        if getattr(args,key):setattr(args,key,getattr(args,key).resolve())
    run(args)
