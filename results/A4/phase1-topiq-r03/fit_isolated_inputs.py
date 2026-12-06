"""Project 429 confirmed dev rows locally; on the training host read only that projection."""
import argparse
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path

import numpy as np

import fr_r03_content as fit
from compare_runs import DEV_SHA, object_sha
from receiver_coco_assets import atomic


SOURCE_SHA="f28a44efd91dc67f468cece3a41232660d06c8ea2971576ad9a91a662e4dac9e"
MANIFEST_SHA="a055b77732363a302dd59942ffc46dc33814d4228dc80cf56487f1e60e9f4403"
PROJECTION_SHA="45c346be492937b53b777a4deec9febb08e0a3f625c8d20539edd7710ea251cb"
PROJECTION=fit.HERE/"phase14/dev_weighted_labels.csv"
FIELDS=["id","manifest_group","weighted_table_group",*fit.STYLES]


def require(ok,why):
    if not ok:
        raise ValueError(why)


def roster(path):
    require(fit.digest(path)==MANIFEST_SHA,"Train/dev manifest digest changed")
    doc=json.loads(path.read_bytes())
    require(set(doc["splits"])=={"train","dev"} and doc["source_sha256"][fit.RATINGS_FILE]==SOURCE_SHA
            and tuple(doc["styles"])==fit.STYLES,"Different split, style order or weighted source")
    rows={s:sorted(v,key=lambda r:r["id"]) for s,v in doc["splits"].items()}
    dev=rows["dev"]
    require(len(dev)==429 and len({r["id"] for r in dev})==429 and len({r["group"] for r in dev})==267
            and all(r["training_split"]=="dev" for r in dev)
            and object_sha([(r["id"],r["group"],r["scores"]) for r in dev])==DEV_SHA,
            "Different frozen development group membership or labels")
    return rows


def export(source,manifest,dest):
    """Original historical table is needed only for this local, ID-allowlisted export."""
    require(fit.digest(source)==SOURCE_SHA,"Original weighted ratings digest changed")
    rows=roster(manifest)
    dev={r["id"]:r for r in rows["dev"]}
    selected={}
    with source.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream,strict=True):
            key=row["id"]
            if key not in dev:
                continue
            require(key not in selected,"Duplicate projected ID")
            selected[key]={"id":key,"manifest_group":dev[key]["group"],"weighted_table_group":row["group"],
                           **{style:row[style] for style in fit.STYLES}}
    require(selected.keys()==dev.keys(),"Missing original label rows")
    text=io.StringIO(newline="")
    writer=csv.DictWriter(text,fieldnames=FIELDS,lineterminator="\n")
    writer.writeheader()
    writer.writerows(selected[key] for key in sorted(selected))
    raw=text.getvalue().encode()
    require(hashlib.sha256(raw).hexdigest()==PROJECTION_SHA,"Decimal labels or canonical projection changed")
    atomic(dest,raw)
    labels(rows,dest)
    receipt=dict(schema="r03-dev-label-projection-1",n_rows=429,n_source_groups=267,n_profile_cells=4290,
                 source_sha256=SOURCE_SHA,manifest_sha256=MANIFEST_SHA,projection_sha256=PROJECTION_SHA,
                 projection_script_sha256=fit.digest(Path(__file__)),
                 n_different_legacy_group_identifiers=sum(r["manifest_group"]!=r["weighted_table_group"] for r in selected.values()),
                 grouping="Frozen Omni experiment group from train_dev.json",retained_split="current Omni development only")
    atomic(dest.with_suffix(".json"),(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n").encode())


def labels(rows,path):
    raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PROJECTION_SHA,"Different isolated weighted development labels")
    reader=csv.DictReader(io.StringIO(raw.decode(),newline=""),strict=True)
    require(reader.fieldnames==FIELDS,"Projection contains unexpected columns or style order")
    dev=rows["dev"]
    matrix=[]
    for r,item in zip(dev,reader,strict=True):
        require(r["id"]==item["id"] and r["group"]==item["manifest_group"],"Projected ID or frozen source group differs")
        values=[float((Decimal(item[s])-1)/9) for s in fit.STYLES]
        require(values==r["scores"],"Decimal labels do not reproduce all development truth cells")
        matrix.append(values)
    return [r["id"] for r in dev],np.asarray(matrix,dtype=np.float64)


def inputs(args):
    """Keep original fit input semantics; use the pinned per-dev-ID projection for label verification."""
    rows=roster(args.manifest)
    ids,truth=labels(rows,args.ratings)
    receipt=json.loads(args.ratings.with_suffix(".json").read_bytes())
    require(receipt["projection_sha256"]==PROJECTION_SHA and receipt["source_sha256"]==SOURCE_SHA
            and receipt["manifest_sha256"]==MANIFEST_SHA and receipt["n_profile_cells"]==4290
            and receipt["projection_script_sha256"]==fit.digest(Path(__file__)),"Isolated label export receipt differs")
    fields=("id","group","author_style","target_path","reference_path","target_sha256","reference_sha256","scores")
    pin={s:[{k:r[k] for k in fields} for r in rr] for s,rr in rows.items()}
    require(hashlib.sha256(fit.canonical_bytes(pin)).hexdigest()==fit.MAIN10_SHA256,"Training/development universe changed")
    pairs=fit.load_pairs(rows,args.archive)
    require(not {r.group for r in pairs["train"]}&{r.group for r in pairs["dev"]},"Training and development share a source group")
    source=args.base_run
    run=fit.load_run(source,"fr",ids,truth,MANIFEST_SHA)
    path=source/"dev_predictions.csv"
    wrong,_=fit.prediction_matrix(path,path.read_bytes(),ids,baseline=False,mismatch_rows={r["id"]:r for r in rows["dev"]})
    with path.open(encoding="utf-8-sig",newline="") as f:
        mapping={r["image_id"]:r["mismatch_reference_id"] for r in csv.DictReader(f,strict=True)}
    require(all(mapping.get(r.id)==r.mismatched_id for r in pairs["dev"]),"Different mismatched reference map")
    raw_style=np.stack((run.predictions,wrong),axis=1)
    report=json.loads((source/"dev_report.json").read_bytes())
    tiers,_,tier_sha=fit.read_tier_scores(source/"dev_reference_tiers.csv",ids,fit.archive_index(pairs["dev"]))
    require(report["dev_reference_tiers"]["status"]=="complete" and
            report["dev_reference_tiers"]["csv_sha256"]==tier_sha and
            np.allclose(tiers[:2].transpose(1,0,2),raw_style,rtol=0,atol=2e-5),
            "Archived matched/mismatched scores fail the frozen style check")
    run.info.update(three_tier_style_sha256=tier_sha,dev_labels_projection_sha256=PROJECTION_SHA,
                    dev_labels_original_source_sha256=SOURCE_SHA,dev_labels_projection_receipt_sha256=fit.digest(args.ratings.with_suffix(".json")))
    style=np.concatenate((raw_style,tiers[2,:,None]),axis=1)
    require(style.shape==(429,3,10) and np.isfinite(style).all(),"Wrong three-tier score grid")
    return rows,pairs,truth,style,run.info,MANIFEST_SHA


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path,help="Local historic weighted table; only the 429 predeclared IDs are numerically read")
    p.add_argument("--manifest",type=Path,default=fit.HERE/"train_dev.json")
    p.add_argument("--output",type=Path,default=PROJECTION)
    a=p.parse_args()
    export(a.source,a.manifest,a.output)
