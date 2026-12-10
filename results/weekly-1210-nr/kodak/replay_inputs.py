"""Counterfactual metadata and image replay through the actual frozen production entry."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import ModuleType
from itertools import product

import numpy as np
from evaluate import EIGHT, OUT, REPO, STYLES, read

WORK = REPO / "work/weekly-1210-nr/replay"
PRIOR = REPO / "work/weekly-1210-fr/download/confirmation/S0_baseline"
R03 = REPO / "work/a6-fr-r03/input/results/A4/phase1-topiq-r03"
CHECKPOINT_SHA = "ed434f0fe1d28ed260f9eedb78c5a23e0184b2996571430fedb179a98d9e431b"
PANEL = ("Oil_Painting","Vector","Origami","Rick_Morty")


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    rows,ids = [],[]
    archive = {(r["source"],r["tag"],r["style"]):r for r in read(EIGHT)}
    for i,(source,tag,style) in enumerate(product(("kodim04","kodim09","kodim18"),("R015","R220"),PANEL)):
        reference = REPO / "experiments/kodak_style_routes/full24/input/sources" / (source+".png")
        original = PRIOR / (source+"-"+tag) / (style+".png")
        next_style = PANEL[(PANEL.index(style)+1) % len(PANEL)]
        other = original.with_name(next_style + ".png")
        alias = WORK / ("anonymous-%03d.png" % i)
        shutil.copyfile(original,alias)
        assert hashlib.sha256(original.read_bytes()).hexdigest() == archive[source,tag,style]["image_sha256"]
        assert hashlib.sha256(other.read_bytes()).hexdigest() == archive[source,tag,next_style]["image_sha256"]
        assert hashlib.sha256(reference.read_bytes()).hexdigest() == archive[source,tag,style]["reference_sha256"]
        for mode,img,request,declared_rate in [("original",original,style,tag),("metadata",alias,style,"R_other"),
                                               ("request",alias,next_style,"R_other"),("pixels",other,style,tag)]:
            rows.append(dict(id=f"{i}-{mode}",image=str(img.relative_to(REPO)),
                             image_sha256=hashlib.sha256(img.read_bytes()).hexdigest(),target_style=request,
                             tag=declared_rate,installed_bpp=float(archive[source,tag,style]["installed_bpp"])
                             if declared_rate==tag else 0.9))
        ids.append((source,tag,style,next_style))
    inventory = WORK/"inventory.csv"
    with inventory.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    output = WORK/"scores.csv"
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0")
    sys.path[:0] = [str(R03),str(REPO)]
    sys.modules.setdefault("fcntl",ModuleType("fcntl"))
    import predict_style_r03 as frozen
    checkpoint = R03/"phase13/runs/nr-256-main10-narrow-s20261120/best.pt"
    args = frozen.arguments(["--repo",str(REPO),"--checkpoint",str(checkpoint),"--checkpoint-sha256",CHECKPOINT_SHA,
                             "--input",str(inventory),"--asset-root",str(REPO),"--output",str(output),
                             "--device","cpu","--threads","1","--batch-size","2","--overwrite"])
    run = frozen.run(args)
    scores = {r["id"]:r for r in read(output)}
    assert len(scores) == len(rows)
    differences = []
    def vector(row):
        return np.array([float(row["prediction_"+y]) for y in STYLES])
    for i,(source,tag,style,next_style) in enumerate(ids):
        orig,meta,request,pixel = (scores[f"{i}-{m}"] for m in ("original","metadata","request","pixels"))
        historical = np.array([float(archive[source,tag,style]["nr_r03_prediction_"+y]) for y in STYLES])
        assert orig["image_sha256"] == meta["image_sha256"] == request["image_sha256"] != pixel["image_sha256"]
        assert float(request["target_style_score"]) == float(request["prediction_"+next_style])
        differences.append(dict(source=source,tag=tag,original_style=style,other_style=next_style,
                                archive_max_abs=np.max(np.abs(vector(orig)-historical)),
                                metadata_max_abs=np.max(np.abs(vector(orig)-vector(meta))),
                                request_vector_max_abs=np.max(np.abs(vector(orig)-vector(request))),
                                requested_head_delta=float(request["target_style_score"])-float(orig["target_style_score"]),
                                pixel_target_delta=float(pixel["target_style_score"])-float(orig["target_style_score"])))
    assert max(r["archive_max_abs"] for r in differences)<2e-5
    assert max(r["metadata_max_abs"] for r in differences)<2e-5
    assert max(r["request_vector_max_abs"] for r in differences)<2e-5
    with (OUT/"counterfactual_inputs.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=differences[0])
        w.writeheader()
        w.writerows(differences)
    (OUT/"counterfactual_receipt.json").write_text(json.dumps(
        {"cases":len(ids),"real_inferences":len(rows),"frozen_run":run},indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
