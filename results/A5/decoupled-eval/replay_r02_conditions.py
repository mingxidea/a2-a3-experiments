"""Extend the historical four-rate R02 perturbations to the exact A5 eight-rate grid."""
import json
from pathlib import Path
import sys

import torch
from a5_runtime import STYLES,arguments,check,image,image_paths,read,save,setup,sha

@torch.inference_mode()
def main():
    parser=arguments(__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    p=setup(args.config,args.device)
    # A3 R02 used default cuDNN TF32 convolutions and FP32 matrix multiplications.
    # The A4/A5 DINO and R03 protocols keep both flags off.
    torch.backends.cudnn.allow_tf32 = True
    old=p["model_repo"].parent
    sys.path.append(str(old/"fr-r02"))
    sys.path.append(str(old/"style-topiq-r01-training"))
    check(old/"fr-r02/fr_content.py","18abd38bb9774a765ac8af15385c56642ce72845986c10d147545ae9efb1cebb")
    check(p["crop"],"fe95c6c28a44b1b782c2449b04ca8e5b0732bee0442eb8bfd0f9acf7d2be5568")
    from fr_target_crop import center_crop
    from fr_pairs import pixels
    from fr_content import load_base,load_head,predict_batch
    from kodak_inputs import source_next
    ckpt=old/"results-r01/fr-transfer-nr-post-attention/best.pt"
    base=load_base(p["model_repo"],ckpt,args.device,expected_sha256="9dc200756fa7197bbdccf9af0ed66946bd54f07307d77ff9ac040df5eb716fa9")
    h=check(old/"results-fr-r02/fit/a05.pt","e4aa58de862734af2d5db75a2f830cfa87743c1a0568cf9a76eccf4572ad6b99")
    head,alpha=load_head(h,ckpt,args.device)
    final=p["final"]/"kodak-final/evaluation"
    rows=read(check(final/"kodak24_8rate_full_metrics_r03.csv","34c0e7cbe35270f65726c48c92d40302d9ecdfe7f6a4eae05962caa1674c8186"))
    groups={}
    refs={}
    for r in rows:
        src=r["source"]
        groups.setdefault(src,[]).append(r)
        if src not in refs:
            ref=check(image_paths(r,p)[1],r["reference_sha256"])
            refs[src]=pixels(image(ref),256).to(args.device)
    results=[]
    errors={"fr_r02_joint":0.,"fr_r02_content":0.}
    for src,group in sorted(groups.items()):
        for start in range(0,len(group),args.batch_size):
            batch=group[start:start+args.batch_size]
            ims=[image(check(image_paths(r,p)[0],r["image_sha256"])) for r in batch]
            for cond in ("intact","mismatched","crop80","crop50"):
                variants=[center_crop(im,int(cond[4:])) for im in ims] if cond.startswith("crop") else ims
                ref=source_next(src) if cond=="mismatched" else src
                target=torch.stack([pixels(im,256) for im in variants]).to(args.device)
                pred=predict_batch(base,head,target,refs[ref].expand_as(target).contiguous(),alpha)
                joint=pred["calibrated"].cpu().tolist()
                content=pred["content"].reshape(-1).cpu().tolist()
                for i,r in enumerate(batch):
                    row=dict(id=r["id"],source=src,style=r["style"],tag=r["tag"],condition=cond,
                             fr_r02_joint=joint[i][STYLES.index(r["style"])],fr_r02_content=content[i])
                    if cond=="intact":
                        for key,archived in [("fr_r02_joint","fr_target_style_score"),("fr_r02_content","fr_content_prediction")]:
                            errors[key]=max(errors[key],abs(row[key]-float(r[archived])))
                    results.append(row)
        print(src,len(results),errors,flush=True)
    target=args.output/"r02_replayed_conditions.csv"
    if len(results)!=7680 or max(errors.values())>2e-5:
        raise ValueError(f"R02 intact reproduction failed: {errors}")
    save(target,results)
    receipt=dict(rows=len(results),intact_max_abs=errors,sha256=sha(target),head_sha256=sha(h),base_sha256=sha(ckpt),
                 cudnn_allow_tf32=True,matmul_allow_tf32=False,batch_size=args.batch_size)
    (args.output/"r02_replay_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
if __name__=="__main__":
    main()

