"""Compare matched-only and reference-regularized KADID FR mid-bridge arms.

python compare_ref_penalty.py --runs runs --output paired_ref_penalty.json

The final comparison requires matched seed pairs 20261120/21/22 and measured
three-tier development CSVs for both arms. --pair CTRL PEN may be repeated to
supply additional locations. --preview allows explicit incomplete inputs for QA.
"""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from build_step_report import inspect_smoke
from compare_runs import HERE, LEGACY, METRICS, RATINGS_FILE, REPO, STYLES, load_run, read_labels
from topiq_evaluate import prediction_matrix
from topiq_paired_intervals import resample

sys.path.insert(0,str(REPO/"fr-r02"))
from fr_eval import REFERENCE_FIELDS, read_predictions as read_tiers
from fr_pairs import ARCHIVE_ROOT, ARCHIVE_SHA256, load_pairs


SEEDS=(20261120,20261121,20261122)
METRIC_NAMES=(*METRICS,"matched_gt_mismatched","matched_gt_degraded")
THRESHOLD=.878
R01_B4="fr-transfer-nr-post-attention"
R01_B8=R01_B4+"-b8-e24"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(ok,msg):
    if not ok:raise ValueError(msg)


def finite(x):
    return float(x) if np.isfinite(x) else None


def digest_obj(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode())


def load_data(manifest,ratings):
    ids,groups,labels,manifest_sha=read_labels(manifest,ratings)
    splits=json.loads(manifest.read_bytes())["splits"]
    pairs=load_pairs(splits,ARCHIVE_ROOT)["dev"]
    archive={r.id:dict(zip(REFERENCE_FIELDS,(r.matched_sha256,r.mismatched_sha256,r.degraded_png_sha256),strict=True))
             for r in pairs}
    ref_ids={r.id:r.mismatched_id for r in pairs}
    return ids,groups,labels,manifest_sha,{r["id"]:r for r in splits["dev"]},archive,ref_ids,{r["id"] for r in splits["train"]}


@dataclass
class Arm:
    info: dict
    config: dict
    matched: np.ndarray
    indicators: np.ndarray
    point: np.ndarray


def load_arm(root, data, *, historical=None, preview=False):
    ids,groups,labels,manifest_sha,dev,archive,mismatch,train_ids=data
    result=load_run(root,"fr",ids,labels,manifest_sha)
    report_raw=(root/"dev_report.json").read_bytes()
    report=json.loads(report_raw)
    cfg=json.loads((root/"protocol.json").read_bytes())
    if not historical:
        checked(cfg==report["protocol"] and cfg["variant"]=="mid-bridge" and cfg["gate_init"]=="kadid"
                and cfg["crop"] and cfg["plcc_weight"]==.15 and cfg["plcc_queue_size"]==0 and cfg["rank_loss"]=="plcc",
                f"Unexpected R03 family or protocol at {root}")
        sm=json.loads((root/"gradient_smoke.json").read_bytes())
        checked(sm==report["gradient_smoke"] and inspect_smoke(sm,cfg,train_ids)["passed"],f"Invalid real first step at {root}")
    raw=(root/"dev_predictions.csv").read_bytes()
    checked(sha(raw)==result.info["predictions_sha256"] and sha(report_raw)==result.info["report_sha256"],
            f"Development outputs changed during read: {root}")
    records=csv.DictReader(io.StringIO(raw.decode("utf-8-sig"),newline=""),strict=True)
    mapping={r["image_id"]:r["mismatch_reference_id"] for r in records}
    checked(mapping==mismatch,f"Different reference permutation at {root}")
    wrong,_=prediction_matrix(root/"dev_predictions.csv",raw,ids,baseline=False,mismatch_rows=dev)
    wins=(result.predictions>wrong).mean(axis=1)
    checked(abs(wins.mean()-report["ref_mismatch"]["matched_preference_win_rate"])<1e-6,
            f"Wrong-reference strict win count disagrees at {root}")
    tier_file=root/"dev_reference_tiers.csv"
    tier_report=report.get("dev_reference_tiers") or {}
    tier_sha=tier_report.get("csv_sha256") if tier_report.get("status")=="complete" else None
    if historical=="R01-b4":
        archive_root=REPO/"results-fr-r02/fit"
        receipt=json.loads((archive_root/"protocol.json").read_bytes())
        checked(receipt["base_checkpoint_sha256"]==result.info["checkpoint_sha256"] and
                receipt["r01_predictions_sha256"]==result.info["predictions_sha256"],"R02 archive points to a different R01 base")
        tier_file=archive_root/"original.csv"
        tier_sha=receipt["outputs_sha256"]["original.csv"]
        checked(tier_sha=="5e85bb53f952b80e0ede2c36d1649eff474daa3631b64449179aef0883123ff3","Unexpected R01 three-tier archive")
    degraded=np.full(len(ids),np.nan)
    actual=None
    if tier_sha and tier_file.is_file():
        trio,_,actual=read_tiers(tier_file,ids,archive)
        checked(actual==tier_sha,f"Three-tier SHA mismatch at {tier_file}")
        checked(np.allclose(trio[0],result.predictions,atol=2e-5,rtol=0) and np.allclose(trio[1],wrong,atol=2e-5,rtol=0),
                f"Three-tier run does not reproduce its base at {root}")
        degraded=(trio[0]>trio[2]).mean(axis=1)
        if not historical:
            checked(tier_report["n"]==429 and abs(degraded.mean()-tier_report["matched_minus_degraded"]["matched_preference_win_rate"])<1e-6,
                    f"Degraded-reference strict win count disagrees at {root}")
    elif not historical and not preview:
        raise ValueError(f"Missing independently verified matched/mismatched/degraded predictions at {root}")
    probs=np.stack((wins,degraded),axis=1)
    info={**result.info,"source_permutation_sha256":digest_obj(mapping),"three_tier_predictions_sha256":actual,
          "reference_weight":None if historical else cfg["reference_rank_weight"],
          "strict_wins_out_of_4290":{m: int(np.rint(probs[:,i].sum()*len(STYLES))) if np.isfinite(probs[:,i]).all() else None
                                     for i,m in enumerate(METRIC_NAMES[-2:])}}
    if not historical:
        trace=json.loads((root/"dev_trace.json").read_bytes())
        penalties=[e["train"]["reference_penalty"] for e in trace]
        checked(penalties and np.isfinite(penalties).all() and min(penalties)>=0 and
                (cfg["reference_rank_weight"]!=0 or max(penalties)==0),f"Reference penalty trace at {root}")
        info.update(first_train_batch_ids=sm["train_ids"], completed_epochs=len(trace),
                    actual_epoch_reference_penalty_range=[min(penalties),max(penalties)])
    point=np.asarray([*[result.absolute["macro"][m] for m in METRICS],*probs.mean(axis=0)])
    return Arm(info,cfg,result.predictions,probs,point)


def identify(paths,explicit,seeds):
    choices={}
    if explicit:
        pairs=explicit
    else:
        pairs=[]
        found={}
        for parent in paths:
            targets=[parent/"dev_report.json"] if (parent/"dev_report.json").exists() else parent.rglob("dev_report.json")
            for f in targets:
                report=json.loads(f.read_bytes());p=report.get("protocol") or {}
                if (p.get("mode")=="fr" and p.get("variant")=="mid-bridge" and p.get("gate_init")=="kadid"
                    and p.get("crop") is True and p.get("plcc_weight")==.15 and p.get("rank_loss")=="plcc"
                    and p.get("plcc_queue_size")==0 and p["seed"] in seeds and p["reference_rank_weight"] in (0.,.05)):
                    k=(p["seed"],p["reference_rank_weight"])
                    if k in found and found[k].resolve()!=f.parent.resolve():
                        raise ValueError(f"Duplicate seeded arm {k}; specify exact --pair directories")
                    found[k]=f.parent
        for s in seeds:
            if (s,0.) in found and (s,.05) in found:
                pairs.append((found[s,0.],found[s,.05]))
    for a,b in pairs:
        left,right=[json.loads((v/"protocol.json").read_bytes()) for v in (a,b)]
        seed=left["seed"]
        checked(seed in seeds and seed not in choices and right["seed"]==seed,"Missing, unexpected or duplicate seed pair")
        checked(left["reference_rank_weight"]==0 and right["reference_rank_weight"]==.05,"Expected 0 versus 0.05 regularization")
        differences=[k for k in (left.keys()|right.keys()) if k!="reference_rank_weight" and left.get(k)!=right.get(k)]
        checked(not differences,f"Seed {seed} arms differ beyond reference penalty: {differences}")
        choices[seed]=(a,b)
    checked(set(choices)==set(seeds),f"Need complete pairs for seeds {seeds}; found {sorted(choices)}")
    return choices


def boot(arms,y,groups,repetitions,rng_seed):
    # The shared ideal-label reference subtracts 1 for correlations and 0 for RMSE.
    order=list(arms)
    draws,_=resample(y,y,[arms[k].matched for k in order],groups,samples=repetitions,seed=rng_seed)
    absolute=draws.mean(axis=-1)
    absolute[:,:,:2]+=1
    names,inv=np.unique(groups,return_inverse=True)
    grouped=np.stack([np.stack([a.indicators[inv==g].sum(0) for g in range(len(names))]) for a in arms.values()])
    sizes=np.bincount(inv)
    rng=np.random.default_rng(rng_seed)
    refdraws=np.empty((len(arms),repetitions,2))
    for i in range(repetitions):
        sample=rng.integers(len(names),size=len(names))
        refdraws[:,i]=grouped[:,sample].sum(axis=1)/sizes[sample].sum()
    all_draws=np.concatenate((absolute,refdraws),axis=2)
    return dict(zip(order,all_draws,strict=True))


def describe(values,draws):
    point=values.mean(axis=0)
    aggregate=draws.mean(axis=0)
    result={}
    for i,m in enumerate(METRIC_NAMES):
        valid=aggregate[np.isfinite(aggregate[:,i]),i]
        result[m]={"estimate":finite(point[i]),"source_ci95":np.quantile(valid,[.025,.975]).tolist() if len(valid)>=2 else None,
                   "valid_draws":len(valid),"seed_sample_sd":finite(values[:,i].std(ddof=1)) if len(values)>1 else None}
    return result


def evaluate(args):
    data=load_data(args.manifest,args.ratings)
    ids,groups,labels,manifest_sha,_,archive,ref_map,_=data
    pairs=identify(args.runs,args.pair,args.seeds)
    arms={}
    across=set()
    for seed,(a,b) in sorted(pairs.items()):
        c=load_arm(a,data,preview=args.preview);p=load_arm(b,data,preview=args.preview)
        checked(c.info["first_train_batch_ids"]==p.info["first_train_batch_ids"],f"First shuffled batch differs for seed {seed}")
        across.add(digest_obj({k:v for k,v in c.config.items() if k not in ("seed","init_checkpoint_sha256")}))
        arms["control",seed],arms["penalty",seed]=c,p
    checked(len(across)==1,"Training configuration differs across seed replications")
    for key,path in (("R01-b4",R01_B4),("R01-b8",R01_B8)):
        arms[key,0]=load_arm(REPO/"results-r01"/path,data,historical=key)
    draws=boot(arms,labels,groups,args.samples,args.bootstrap_seed)
    values={k:v.point for k,v in arms.items()}
    def summarise(keys,comparison=()):
        a=np.stack([values[k] for k in keys]);b=np.stack([draws[k] for k in keys])
        if comparison:
            a-=np.stack([values[k] for k in comparison]);b-=np.stack([draws[k] for k in comparison])
        return {"metrics":describe(a,b),
                "point_by_seed":{str(k[1]) if k[0] in ("control","penalty") else "fixed_checkpoint":
                                 {m:finite(v) for m,v in zip(METRIC_NAMES,x,strict=True)} for k,x in zip(keys,a,strict=True)}}
    ctrl=[("control",s) for s in sorted(pairs)];pen=[("penalty",s) for s in sorted(pairs)]
    contrasts={"penalty_minus_control":summarise(pen,ctrl)}
    later=[s for s in sorted(pairs) if s!=20261120]
    if later:
        contrasts["penalty_minus_control_replications_only"]=summarise([("penalty",s) for s in later],[("control",s) for s in later])
    for name in ("R01-b4","R01-b8"):
        for group,keys in (("control",ctrl),("penalty",pen)):
            contrasts[f"{group}_minus_{name}"]=summarise(keys,[(name,0)]*len(keys))
    arms_summary={"control":summarise(ctrl),"penalty":summarise(pen),**{k:summarise([(k,0)]) for k in ("R01-b4","R01-b8")}}
    return {"status":"preview" if args.preview else "complete_three_seed_comparison",
            "split":"dev","images":len(ids),"source_groups":len(set(groups)),"styles":list(STYLES),"seeds":sorted(pairs),
            "manifest_sha256":manifest_sha,"dev_archive_sha256":ARCHIVE_SHA256["dev_pairs.csv"],
            "wrong_reference_map_sha256":digest_obj(ref_map),"reference_tier_digests_by_id_sha256":digest_obj(archive),
            "selection_timing":"Primary seed 20261120 was seen before fixing this comparison; seeds 20261121 and 20261122 are independent replications.",
            "bootstrap":{"samples":args.samples,"seed":args.bootstrap_seed,"unit":"whole paired source group",
                         "method":"same resampled source groups for both arms, all seeds, teachers and R01 controls; within-seed deltas averaged per draw",
                         "ci":"2.5% and 97.5% percentiles conditional on supplied seeds; seed SD is separate"},
            "estimands":{"style":"matched pure-style SRCC/PLCC/RMSE macro average across ten calibrated profiles",
                         "reference":"strict matched probability > paired alternate for each of 4290 target/profile combinations; fractions, ties receive 0",
                         "degraded":"matched and degraded probabilities from the same three-tier inference; unavailable R01 b8 degraded results are null",
                         "direction":"penalty minus matched-only or named R01; lower RMSE is better"},
            "arms":arms_summary,"paired_contrasts":contrasts,
            "input_runs":{f"{k[0]}-{k[1]}" if k[0] in ("control","penalty") else k[0]:a.info for k,a in arms.items()},
            "pure_style_threshold":THRESHOLD,
            "three_seed_style_gate":{k:None if args.preview else v["metrics"]["srcc"]["estimate"]>=THRESHOLD
                                     for k,v in arms_summary.items() if k in ("control","penalty")}}


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs",nargs="+",type=Path,default=[HERE/"runs"])
    p.add_argument("--pair",nargs=2,type=Path,action="append",metavar=("MATCHED_ONLY","REF_005"))
    p.add_argument("--manifest",type=Path,default=HERE/"train_dev.json")
    p.add_argument("--ratings",type=Path,default=LEGACY/"data"/RATINGS_FILE)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--samples",type=int,default=2000)
    p.add_argument("--bootstrap-seed",type=int,default=20261120)
    p.add_argument("--preview",action="store_true",help="QA only. Explicit seed subset and absent degraded data allowed")
    a=p.parse_args()
    if (a.samples<2 or len(set(a.seeds))!=len(a.seeds) or not set(a.seeds)<=set(SEEDS) or
            not a.preview and (set(a.seeds)!=set(SEEDS) or a.samples!=2000)):
        p.error("Final analysis needs exactly the three protocol seeds and 2000 resamples")
    out=evaluate(a)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile("w",dir=a.output.parent,encoding="utf-8",delete=False) as f:
        path=Path(f.name)
        try:
            json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")
        except BaseException:
            path.unlink(missing_ok=True);raise
    try:path.replace(a.output)
    finally:path.unlink(missing_ok=True)


if __name__=="__main__":
    main()
