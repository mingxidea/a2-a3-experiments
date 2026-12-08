"""Recompute intact first, then the exact A4 crop/reference perturbations on 1,920 decoded PNGs."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

import torch
from a5_runtime import Dino, METRICS, arguments, check, image, image_paths, read, save, setup, sha

@torch.inference_mode()
def main():
    parser=arguments(__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    p=setup(args.config,args.device)
    check(p["crop"],"fe95c6c28a44b1b782c2449b04ca8e5b0732bee0442eb8bfd0f9acf7d2be5568")
    from fr_target_crop import center_crop
    from kodak_inputs import CONDITIONS, source_next
    final=p["final"]/"kodak-final/evaluation"
    rows=read(check(final/"kodak24_8rate_full_metrics_r03.csv","34c0e7cbe35270f65726c48c92d40302d9ecdfe7f6a4eae05962caa1674c8186"))
    conditions=read(check(final/"kodak_conditions.csv","36ea77adf62d3a58485164639980686baca226bec6ea50ab1fd8a810632bfcf5"))
    spatial=read(check(p["base"]/"phase0-audit/dino_spatial_eight_rates.csv","8645288af79b5409ecb48f8335f59b493df9c7b9289303e61cc0b043e5081b51"))
    lookup={r["id"]:r for r in spatial}
    items={(r["id"],r["condition"]):r for r in conditions}
    sources=sorted({r["source"] for r in rows})
    if len(rows)!=1920 or len(items)!=7680 or len(lookup)!=1920 or len(sources)!=24:
        raise ValueError("Incomplete frozen grid")
    model=Dino(p,args.device)
    paths={}; refs={}; refshas={}
    for r in rows:
        path,ref=image_paths(r,p)
        paths[r["id"]]=check(path,r["image_sha256"])
        source=r["source"]
        if source not in refs:
            refs[source]=model.features([image(check(ref,r["reference_sha256"]))])
            refshas[source]=r["reference_sha256"]
        elif refshas[source]!=r["reference_sha256"]:
            raise ValueError("Reference bytes vary within source")
    results=[]
    errors={k:0.0 for k in METRICS}
    for phase in ("intact","crops"):
        for source in sources:
            group=[r for r in rows if r["source"]==source]
            for i in range(0,len(group),args.batch_size):
                batch=group[i:i+args.batch_size]
                images=[image(paths[r["id"]]) for r in batch]
                for cond in (("intact","mismatched") if phase=="intact" else ("crop80","crop50")):
                    images_in=[center_crop(im,int(cond[4:])) for im in images] if cond.startswith("crop") else images
                    if cond!="mismatched":
                        features=model.features(images_in)
                    reference=source_next(source) if cond=="mismatched" else source
                    pairs=model.pair(features,refs[reference])
                    vals={k:pairs[k].tolist() for k in METRICS}
                    for j,r in enumerate(batch):
                        archived=items[(r["id"],cond)]
                        if (archived["evaluated_reference_source"]!=reference or
                            archived["evaluated_reference_sha256"]!=refshas[reference] or
                            archived["image_sha256"]!=r["image_sha256"]):
                            raise ValueError(f"Condition archive mismatch: {r['id']}")
                        row={k:archived[k] for k in ("id","source","style","tag","image_sha256","reference_sha256","condition",
                                                     "evaluated_reference_source","evaluated_reference_sha256")}
                        row.update({k:vals[k][j] for k in METRICS})
                        if cond=="intact":
                            for k in METRICS:
                                errors[k]=max(errors[k],abs(float(lookup[r["id"]][k])-row[k]))
                        results.append(row)
            print(phase,source,len(results),errors,flush=True)
        if phase=="intact" and max(errors[k] for k in ("dino_cls","dino_mix"))>2e-5:
            raise ValueError(f"Failed intact reproduction before crop evaluation: {errors}")
    assert Counter(r["condition"] for r in results)=={c:1920 for c in CONDITIONS}
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/"kodak24_dino_conditions.csv"
    save(target,results)
    receipt=dict(rows=len(results),intact_max_abs=errors,reference_count=len(refs),sha256=sha(target),
                 dtype="float32",device=args.device,batch_size=args.batch_size,dino_files=model.hashes,
                 crop_sha256=sha(p["crop"]),torch_version=torch.__version__)
    (args.output/"conditions_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

