"""Verify the Kodak24 byte roster or score an explicitly frozen NR/FR/content bundle."""

import argparse
import csv
import fcntl
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import tarfile
from tempfile import NamedTemporaryFile
import time

from kodak_inputs import (CONDITIONS, PHASE0, SOURCES, STYLES, checked, digest, source_next, stable_sha,
                          verify_inputs)

sys.path.insert(0, str(PHASE0))
from fill_official_topiq import save_csv, write_atomic

META = ("id","source","style","tag","asset_set","image_sha256","reference_sha256","condition",
        "evaluated_reference_source","evaluated_reference_sha256")
COLS = tuple(prefix+s for prefix in ("nr_r03_prediction_","fr_r03_style_prediction_","fr_r03_joint_prediction_")
             for s in STYLES) + ("fr_r03_content_prediction",)


def write_json(path, data):
    write_atomic(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n")


def pack_inputs(args):
    """Portable byte-identical evaluation payload, without any model checkpoint."""
    from kodak_inputs import POINTS
    data = verify_inputs(args)
    members = [(p,f"targets/{key}.png") for key,p in data.targets.items()]
    members += [(p,f"references/{source}.png") for source,p in data.refs.items()]
    members += [(args.inventory,"tables/eight_rate.csv"),(args.spatial,"tables/dino_spatial_eight_rates.csv"),
                (args.repo/POINTS,"tables/cf68630/"+POINTS)]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise ValueError("Choose a new portable archive path")
    with NamedTemporaryFile(dir=args.output.parent,delete=False) as f:
        tmp=Path(f.name)
    try:
        with tarfile.open(tmp,"w",format=tarfile.USTAR_FORMAT) as tar:
            for p,n in sorted(members,key=lambda x:x[1]):
                info=tarfile.TarInfo(n)
                info.size=p.stat().st_size
                info.mode=0o644
                with p.open("rb") as stream:
                    tar.addfile(info,stream)
        import os
        os.link(tmp,args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{args.output.name} {digest(args.output)} {len(members)} files")


def run_score(args):
    import torch
    from kodak_models import lock_files, load_models, score_batch, read_rgb
    lock, assets, selection = lock_files(args)
    data = verify_inputs(args)
    run = args.output
    run.mkdir(exist_ok=True, parents=True)
    with (run / ".score.lock").open("ab") as file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX)
        models, koniq, head, kind, calibration = load_models(args, lock, assets, selection)
        versions = {p:importlib.metadata.version(p) for p in ("torch","torchvision","numpy","Pillow","pyiqa","timm")}
        from kodak_inputs import PHASE1
        pipeline_files = [*map(Path, (__file__, sys.modules["kodak_models"].__file__, sys.modules["kodak_inputs"].__file__)),
                          PHASE1/"r03_model.py",PHASE1/"train_style_r03.py",PHASE1/"train_style_ablation.py",
                          PHASE1/"fr_r03_features.py",PHASE1/"fr_r03_content.py",
                          args.model_repo/"fr-r02/fr_content.py",args.model_repo/"fr-r02/fr_target_crop.py"]
        env = dict(versions=versions, platform=platform.platform(), device=args.device, threads=args.threads,
                   batch_size=args.batch_size, dtype="fp32", cuda=torch.version.cuda, tf32=False,
                   device_name=torch.cuda.get_device_name(args.device) if torch.device(args.device).type=="cuda" else "cpu")
        identity = dict(freeze_sha256=args.freeze_sha256, model_sha256={k: lock[k]["sha256"] for k in assets},
                        inputs=data.receipt, runtime=env, styles=list(STYLES), conditions=list(CONDITIONS),
                        calibration=calibration, style_geometry={k:v[1] for k,v in models.items()},
                        source_sha256={p.name:digest(p) for p in pipeline_files})
        protocol = stable_sha(identity)
        rp = run/"protocol.json"
        if rp.exists() and json.loads(rp.read_bytes()).get("protocol_sha256") != protocol:
            raise ValueError("Output directory already belongs to different frozen weights, inputs or runtime")
        write_json(rp, dict(protocol_sha256=protocol,**identity))
        chunks = run/".sources"
        chunks.mkdir(exist_ok=True)
        all_rows, receipts = [], {}
        for source in SOURCES:
            start = time.monotonic()
            src = [r for r in data.rows if r["source"]==source]
            out = chunks/(source+".csv")
            meta = chunks/(source+".json")
            wrong = source_next(source)
            if meta.exists():
                prior = json.loads(meta.read_bytes())
                if prior["protocol_sha256"]!=protocol or prior["source"]!=source:
                    raise ValueError("Source cache is incompatible")
                with checked(out, prior["csv_sha256"]).open(encoding="utf-8",newline="") as f:
                    part = list(csv.DictReader(f))
            else:
                ref = read_rgb(data.refs[source], data.ref_shas[source])
                alt = read_rgb(data.refs[wrong], data.ref_shas[wrong])
                part = []
                for idx in range(0,len(src),args.batch_size):
                    rows = src[idx:idx+args.batch_size]
                    originals = [read_rgb(data.targets[r["id"]], r["image_sha256"]) for r in rows]
                    scores = score_batch(models,koniq,head,kind,originals,ref,alt,args.device)
                    for j,r in enumerate(rows):
                        for cond in CONDITIONS:
                            rs = wrong if cond=="mismatched" else source
                            item = {k:r[k] for k in META[:7]}
                            item.update(condition=cond,evaluated_reference_source=rs,evaluated_reference_sha256=data.ref_shas[rs])
                            item.update(zip(COLS,scores[cond][j].astype(float).tolist(),strict=True))
                            part.append(item)
                save_csv(out,part)
                write_json(meta,dict(source=source,protocol_sha256=protocol,csv_sha256=digest(out)))
            expected = [(r["id"],c,data.ref_shas[wrong if c=="mismatched" else source]) for r in src for c in CONDITIONS]
            if [(r["id"],r["condition"],r["evaluated_reference_sha256"]) for r in part] != expected:
                raise ValueError("Source cache record keys or reference digests differ")
            all_rows.extend(part)
            receipts[source] = digest(out)
            print(f"{source} {len(src)} targets x four conditions complete in {time.monotonic()-start:.1f}s",flush=True)
        if len(all_rows)!=7680:
            raise ValueError("Missing Kodak target/condition scores")
        intact = [r for r in all_rows if r["condition"]=="intact"]
        full_csv = run/"kodak_conditions.csv"
        intact_csv = run/"kodak_intact.csv"
        save_csv(full_csv,all_rows)
        save_csv(intact_csv,intact)
        write_json(run/"inference_receipt.json",dict(schema=1,freeze_sha256=args.freeze_sha256,
                   protocol_sha256=protocol,protocol_file_sha256=digest(rp),rows=len(intact),condition_rows=len(all_rows),
                   source_csv_sha256=receipts,outputs_sha256={p.name:digest(p) for p in (full_csv,intact_csv)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    audit = sub.add_parser("verify-inputs",help="Verify all PNGs and baselines; loads no models")
    pack = sub.add_parser("pack-inputs",help="Make a portable tar of verified original bytes and three tables")
    score = sub.add_parser("score",help="Score one checksum-bound, locked model bundle")
    for s in (audit,pack,score):
        s.add_argument("--repo",type=Path,required=True,help="cf68630 checkout containing the original technical table")
        s.add_argument("--inventory",type=Path,required=True)
        s.add_argument("--new-assets",type=Path)
        s.add_argument("--unified-assets",type=Path,help="Optional portable root: targets/<id>.png and references/<source>.png")
        s.add_argument("--old-assets",type=Path,help="Defaults to --repo")
        s.add_argument("--spatial",type=Path,default=PHASE0/"dino_spatial_eight_rates.csv")
        s.add_argument("--output",type=Path,required=True)
    score.add_argument("--freeze",type=Path,required=True)
    score.add_argument("--freeze-sha256",required=True)
    score.add_argument("--artifact-root",type=Path)
    score.add_argument("--model-repo",type=Path,required=True,help="Runnable checkout with original CFANet/pipeline sources")
    score.add_argument("--weight-dir",type=Path)
    score.add_argument("--device",default="cpu")
    score.add_argument("--batch-size",type=int,default=4)
    score.add_argument("--threads",type=int,default=4)
    a = p.parse_args()
    if not (a.unified_assets or a.new_assets):
        p.error("Specify --new-assets or --unified-assets")
    if a.command=="verify-inputs":
        a.output.parent.mkdir(exist_ok=True,parents=True)
        write_json(a.output,verify_inputs(a).receipt)
    elif a.command=="pack-inputs":
        pack_inputs(a)
    else:
        if min(a.threads,a.batch_size)<1 or (a.device!="cpu" and a.device.split(":")[0]!="cuda"):
            p.error("Choose a CPU/CUDA device and positive thread/batch counts")
        run_score(a)


if __name__=="__main__":
    main()
