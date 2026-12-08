"""Score image/reference/style CSVs with frozen R03 style and DINO spatial content axes."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from a5_runtime import Dino, FREEZE_SHA, KONIQ_SHA, METRICS, NR_SHA, STYLES, arguments, check, image, read, save, setup, sha

QUALITY={
    "topiq_nr":("e43cc01764c344973fd73b16eea74400125b86323812a8c752c43bf8f8754f9b",[KONIQ_SHA]),
    "liqe":("0a8f58a56d87ce95a7ead8776e4755772b17c995a200c3247dffdb6503e72203",
            ["404c1a20ccfa75658b01f6a36ae0cc004b0a0ca8f950f5335b9e9f6d9bf186a3","40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"])
}
def quality(inputs,scores,p):
    """Use hash-pinned A3 workers. Fresh process and SHA-bound score files per metric."""
    from fill_official_topiq import SOURCES
    with TemporaryDirectory(prefix="a5-iqa-") as tmp:
        root=Path(tmp)
        for name,expected in SOURCES.items():
            dst=root/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(check(p["model_repo"]/name,expected),dst)
        model_paths={
            "work/topiq/weights/cfanet_nr_koniq_res50-9a73138b.pth":(p["koniq"],KONIQ_SHA),
            "work/kodak-nr/liqe/weights/liqe_koniq.pt":(p["liqe_weights"]/"liqe_koniq.pt",QUALITY["liqe"][1][0]),
            "work/kodak-nr/liqe/torch/hub/clip/ViT-B-32.pt":(p["liqe_weights"]/"ViT-B-32.pt",QUALITY["liqe"][1][1]),
        }
        for name,(src,digest) in model_paths.items():
            target=root/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.symlink_to(check(src,digest).resolve())
        text_cache=root/"work/kodak-nr/liqe/torch/hub/pyiqa/liqe_text_feat.pt"
        text_cache.parent.mkdir(parents=True,exist_ok=True)
        manifest=root/"input.json"
        manifest.write_text(json.dumps(inputs),encoding="utf-8")
        receipts={}
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",HIP_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",USE_TF="0",
                 CODEC_PROJECT_ROOT=str(root),PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                 OPENBLAS_NUM_THREADS="2",TORCH_HOME=str(root/"work/kodak-nr/liqe/torch"))
        for metric,(protocol,weights) in QUALITY.items():
            folder=root/metric
            args=[sys.executable,"-B",str(root/"results/A3/rd-k32768/score.py"),"--worker",metric,"--input",str(manifest),
                  "--workspace",str(folder),"--torch-hub",str(root/"work/kodak-nr/liqe/torch/hub")]
            subprocess.run(args,env=env,check=True)
            dest=folder/"scores"
            receipt=json.loads((dest/(metric+".receipt.json")).read_bytes())
            cache=dest/(metric+".current.json")
            values=json.loads(cache.read_bytes())
            if (receipt["protocol"]!=protocol or sorted(receipt["weights_sha256"].values())!=sorted(weights) or
                receipt["inventory_sha256"]!=sha(manifest) or receipt["missing"]!=0 or receipt["scored"]!=len(scores) or
                len(values)!=len(scores) or receipt["pid"]==os.getpid()):
                raise ValueError(f"Official worker did not satisfy the frozen protocol: {metric}")
            for s,v in zip(scores,values,strict=True):
                if not math.isfinite(v[metric]):
                    raise ValueError(f"Nonfinite {metric}")
                s[{"liqe":"liqe_cpu","topiq_nr":"official_topiq_nr_cpu"}[metric]]=v[metric]
            receipts[metric]=dict(receipt,current_scores_sha256=sha(cache),cache_sha256=sha(dest/(metric+".json")))
            if metric=="liqe":
                receipts[metric]["text_cache_sha256"]=sha(text_cache)
        if receipts["liqe"]["pid"]==receipts["topiq_nr"]["pid"]:
            raise ValueError("Quality workers share a PID")
        return receipts

@torch.inference_mode()
def main():
    parser=arguments(__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--asset-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--with-official-quality",action="store_true")
    args=parser.parse_args()
    p=setup(args.config,args.device)
    from kodak_models import style_model,style_scores
    root=args.asset_root.resolve(strict=True)
    freeze=check(p["final"]/"kodak-final/r03_frozen.json",FREEZE_SHA)
    lock=json.loads(freeze.read_bytes())
    if lock["status"]!="locked" or tuple(lock["styles"])!=STYLES or lock["nr"]["sha256"]!=NR_SHA or lock["koniq_sha256"]!=KONIQ_SHA:
        raise ValueError("Unexpected frozen model manifest")
    check(p["koniq"],KONIQ_SHA)
    os.environ["A4_TOPIQ_WEIGHTS"]=str(p["koniq"].parent)
    style_model_spec=style_model(p["model_repo"],check(p["nr"],NR_SHA),NR_SHA,"nr",args.device)
    dino=Dino(p,args.device)
    inputs=[]
    for i,r in enumerate(read(args.input)):
        item=dict(id=r.get("id") or str(i+1),style=r["style"])
        if item["style"] not in STYLES:
            raise ValueError(f"Unknown style in input row {i+1}")
        for role in ("image","reference"):
            path=(root/r[role]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f"{role} leaves asset root in input row {i+1}")
            item[role],item[role+"_sha256"]=str(path),sha(path)
        inputs.append(item)
    if not inputs or args.batch_size<1 or len({r["id"] for r in inputs})!=len(inputs):
        raise ValueError("Require a nonempty CSV, distinct ids and positive batch size")
    output=[]
    for start in range(0,len(inputs),args.batch_size):
        batch=inputs[start:start+args.batch_size]
        targets=[image(r["image"]) for r in batch]
        refs=[image(r["reference"]) for r in batch]
        values={k:v.tolist() for k,v in dino.pair(dino.features(targets),dino.features(refs)).items()}
        style=style_scores(style_model_spec,targets,None,args.device).tolist()
        for i,r in enumerate(batch):
            score=dict(id=r["id"],style=r["style"],image_sha256=r["image_sha256"],reference_sha256=r["reference_sha256"])
            score.update({"nr_r03_"+s:style[i][j] for j,s in enumerate(STYLES)})
            score["nr_r03_target"]=score["nr_r03_"+r["style"]]
            score.update({k:values[k][i] for k in METRICS})
            output.append(score)
    receipt=dict(inputs_sha256=sha(args.input),freeze_sha256=FREEZE_SHA,nr_sha256=NR_SHA,koniq_sha256=KONIQ_SHA,
                 dino_sha256=dino.hashes,rows=len(output),device=args.device,torch_version=torch.__version__)
    if args.with_official_quality:
        receipt["official_workers"]=quality(inputs,output,p)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save(args.output,output)
    receipt["output_sha256"]=sha(args.output)
    args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

