"""Build eight deterministic image/reference/style rows and compare the normal CLI to archived predictions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from a5_runtime import METRICS, STYLES, check, image_paths, read, save, sha

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path(__file__).with_name("cloud_paths.json"))
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).parent)
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--with-official-quality",action="store_true")
    args=parser.parse_args()
    p={k:Path(v) for k,v in json.loads(args.config.read_text(encoding="utf-8")).items()}
    root=p["new"].parent
    rows=read(check(p["final"]/"kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv","34c0e7cbe35270f65726c48c92d40302d9ecdfe7f6a4eae05962caa1674c8186"))
    rates=sorted({r["tag"] for r in rows})
    chosen=[next(r for r in rows if r["source"]==f"kodim{i+1:02}" and r["style"]==STYLES[i] and r["tag"]==t)
            for i,t in enumerate(rates)]
    inventory=[]
    for r in chosen:
        target,ref=image_paths(r,p)
        inventory.append(dict(id=r["id"],image=str(check(target,r["image_sha256"]).relative_to(root)),
                              reference=str(check(ref,r["reference_sha256"]).relative_to(root)),style=r["style"]))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    inputs=args.output_dir/"smoke_inputs.csv"
    output=args.output_dir/"smoke_scores.csv"
    save(inputs,inventory)
    command=[sys.executable,"-B",str(Path(__file__).with_name("predict_decoupled_a5.py")),"--input",str(inputs),"--output",str(output),
             "--asset-root",str(root),"--config",str(args.config),"--device",args.device]
    if args.with_official_quality:
        command.append("--with-official-quality")
    subprocess.run(command,check=True)
    scored=read(output)
    errors={}
    for k in (*METRICS,*["nr_r03_"+s for s in STYLES],"nr_r03_target"):
        archived="nr_r03_prediction_"+k[len("nr_r03_"):] if k.startswith("nr_r03_") else k
        if k=="nr_r03_target":
            archived="nr_r03_target_style_score"
        errors[k]=max(abs(float(a[k])-float(b[archived])) for a,b in zip(scored,chosen,strict=True))
    if [r["id"] for r in scored]!=[r["id"] for r in chosen] or max(errors.values())>2e-5:
        raise ValueError(f"Smoke reproduction failed: {errors}")
    receipt=dict(rows=8,max_absolute=max(errors.values()),max_abs_by_field=errors,tolerance=2e-5,
                 ids=[r["id"] for r in scored],input_sha256=sha(inputs),output_sha256=sha(output),
                 device=args.device,passed=True)
    (args.output_dir/"smoke_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
if __name__=="__main__":
    main()

