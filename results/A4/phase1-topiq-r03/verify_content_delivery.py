"""Independently recheck returned content checkpoints, score files, means and grouped win-rate CIs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr
import torch

import fit_isolated_inputs as isolated
import fr_r03_content as fit
from receiver_coco_assets import atomic


SEEDS=(20261120,20261121,20261122)
MODELS=("f0-archive","f1-archive","f1-spatial","f1-spatial-inverse")
WINS=("crop80_content_win","content_matched_gt_wrong","joint_matched_gt_wrong","joint_matched_gt_degraded","content_matched_gt_degraded")


def read_outputs(path,pairs,raw_expected):
    with path.open(encoding="utf-8",newline="") as f:
        source=list(csv.DictReader(f,strict=True))
    table={(r["image_id"],r["tier"]):r for r in source}
    tiers=fit.TIERS["dev"]
    isolated.require(len(source)==len(table)==len(pairs)*len(tiers),"Duplicate or missing output rows")
    content=[];raw=[];joint=[]
    for pair in pairs:
        rr=[table[pair.id,t] for t in tiers]
        for record,t in zip(rr,tiers,strict=True):
            isolated.require(record["group"]==pair.group and record["reference_sha256"]==fit.reference_hash(pair,t),
                             "Source or reference changed in a score file")
        content.append([float(r["content_score"]) for r in rr])
        raw.append([[float(r["style_"+s]) for s in fit.STYLES] for r in rr[:3]])
        joint.append([[float(r["joint_"+s]) for s in fit.STYLES] for r in rr[:3]])
    c,s,j=map(np.asarray,(content,raw,joint))
    isolated.require(np.array_equal(s,raw_expected) and np.isfinite(c).all() and np.isfinite(j).all(),
                     "Predicted style axis or finite-score check failed")
    return c,s,j


def correlations(x,y):
    return np.asarray([np.mean([spearmanr(a,b).statistic for a,b in zip(x.T,y.T,strict=True)]),
                       np.mean([pearsonr(a,b).statistic for a,b in zip(x.T,y.T,strict=True)]),
                       np.sqrt(np.mean((x-y)**2,axis=0)).mean()])


def compute(folder,base,features,output):
    from types import SimpleNamespace
    freeze=json.loads((folder/"fr_content_freeze.json").read_bytes())
    paired=json.loads((folder/"paired_content_dev.json").read_bytes())
    rows,pairs,y,expected,_,_=isolated.inputs(SimpleNamespace(manifest=fit.HERE/"train_dev.json",ratings=isolated.PROJECTION,
                                                              archive=fit.ARCHIVE_ROOT,base_run=base))
    dev=pairs["dev"]
    torch.set_num_threads(2)
    panels={kind:fit.read_panel(features/"dev_features.npz","dev",rows["dev"],dev,isolated.MANIFEST_SHA,kind,"archive")
            for kind in ("f0","f1")}
    archive=np.asarray([r.content[2] for r in dev])
    groups=np.asarray([r.group for r in dev])
    group_names,indices=np.unique(groups,return_inverse=True)
    isolated.require(len(group_names)==267 and len(dev)==429,"Unexpected grouping")
    rng=np.random.default_rng(SEEDS[0])
    multiplicity=np.stack([np.bincount(rng.integers(267,size=267),minlength=267)[indices] for _ in range(2000)])
    base_sha=fit.digest(base/"best.pt")
    isolated.require(freeze["head_seed"]==SEEDS[0] and freeze["style_base"]["checkpoint_sha256"]==base_sha
         and paired["freeze_sha256"]==fit.digest(folder/"fr_content_freeze.json")
         and all(freeze[s+"_features_sha256"]==fit.digest(features/(s+"_features.npz")) for s in ("train","dev")),
         "Final freeze or input digest mismatch")
    check={}
    all_wins={}
    baseline=correlations(expected[:,0],y)
    for name in MODELS:
        p=folder/name
        rec=json.loads((p/"fit_report.json").read_bytes())
        isolated.require(rec["frozen_seed"]==SEEDS[0] and rec["protocol"]["base"]["checkpoint_sha256"]==base_sha
           and [r["seed"] for r in rec["seeds"]]==list(SEEDS)
           and paired["fit_report_sha256"][name]==fit.digest(p/"fit_report.json")
           and all(fit.digest(p/f)==sha for f,sha in rec["outputs_sha256"].items()),"Incomplete or different model bundle")
        metrics=[];wins=[];max_joint_error=0.;max_head_error=0.
        for seed in SEEDS:
            saved=torch.load(p/f"seed-{seed}.pt",weights_only=True,map_location="cpu")
            isolated.require(saved["seed"]==seed and saved["style_checkpoint_sha256"]==base_sha
                 and saved["protocol_sha256"]==rec["protocol_sha256"] and saved["backbone_sha256"]==fit.KONIQ_SHA,
                 "Saved model has a different seed, encoder or style base")
            c,s,j=read_outputs(p/f"dev_predictions_seed-{seed}.csv",dev,expected)
            panel=panels[saved["feature_set"]]
            head=fit.load_frozen(p/f"seed-{seed}.pt",feature_names=panel.names,feature_backbone_sha256=fit.KONIQ_SHA,
                                 style_checkpoint_sha256=base_sha)
            with torch.inference_mode():
                content_check=head(panel.x).numpy()
            max_head_error=max(max_head_error,float(np.max(np.abs(content_check-c))))
            isolated.require(max_head_error<=2e-5,"CPU replay of frozen content features differs from scored rows")
            tau=saved["head"]["anchors"].numpy();alpha=saved["head"]["alphas"].numpy()
            penalty=alpha*np.maximum(tau-c[:,:3,None],0)
            joint_check=np.where(penalty==0,s,expit(logit(s)-penalty))
            max_joint_error=max(max_joint_error,float(np.max(np.abs(j-joint_check))))
            isolated.require(max_joint_error<3e-7 and np.all(j<=s+1e-14),"Joint scores miss the saved one-sided hinge")
            jj=correlations(j[:,0],y)
            metrics.append([spearmanr(c[:,2],archive).statistic,*jj,*(jj-baseline)])
            wins.append(np.column_stack((c[:,0]>c[:,3],c[:,0]>c[:,1],(j[:,0]>j[:,1]).mean(axis=1),
                                         (j[:,0]>j[:,2]).mean(axis=1),c[:,0]>c[:,2])))
        measure_names=("degraded_srcc","joint_matched_pure_style_srcc","joint_matched_pure_style_plcc",
                       "joint_matched_pure_style_rmse","joint_minus_base_pure_style_srcc",
                       "joint_minus_base_pure_style_plcc","joint_minus_base_pure_style_rmse")
        expected_report=paired["summary"][name]["absolute"]
        for k,v in zip(measure_names,np.mean(metrics,axis=0),strict=True):
            isolated.require(np.isclose(v,expected_report[k]["mean"],atol=1e-12,rtol=0),"Independent macro metric differs: "+k)
        all_wins[name]=np.mean(wins,axis=0)
        check[name]=dict(n_seeds=3,dev_rows_per_seed=1716,n_reference_comparisons_per_style_model=4290,
                         scipy_metric_checks=len(measure_names),max_joint_error_from_serialized_scores=max_joint_error,
                         max_content_error_on_independent_cpu=max_head_error)
    for name,values in all_wins.items():
        for field,x in (("absolute",values),("minus_paired_seed_f0",values-all_wins["f0-archive"])):
            draws=multiplicity@x/multiplicity.sum(axis=1)[:,None]
            q=np.quantile(draws,[.025,.975],axis=0)
            for i,measure in enumerate(WINS):
                stored=paired["summary"][name][field][measure]
                isolated.require(stored["valid_draws"]==2000 and np.allclose(
                    [x[:,i].mean(),q[0,i],q[1,i]],[stored["mean"],*stored["interval95"]],rtol=0,atol=1e-12),
                    "Independent paired-source win-rate interval failed: "+name+"/"+field+"/"+measure)
    named=folder/freeze["head_path"]
    chosen=freeze["selected_configuration"]
    isolated.require(fit.digest(named)==fit.digest(folder/chosen/f"seed-{SEEDS[0]}.pt")==freeze["head_sha256"],
                     "Frozen primary head differs from its selected family")
    packed={"schema":"r03-post-transfer-content-verification-1","checkpoint_files_checked":12,"n_numeric_dev_labels":int(y.size),
            "n_dev_sources":len(group_names),"bootstrap_samples_recomputed":len(multiplicity),
            "win_interval_triplets_recomputed":len(MODELS)*len(WINS)*2,"families":check,"selected":chosen,
            "selected_development_status":freeze["status"],"style_base_sha256":base_sha,
            "frozen_content_sha256":freeze["head_sha256"],"paired_content_dev_sha256":fit.digest(folder/"paired_content_dev.json"),
            "dev_label_projection_sha256":isolated.PROJECTION_SHA,"script_sha256":fit.digest(Path(__file__))}
    atomic(output,(json.dumps(packed,ensure_ascii=False,indent=2)+"\n").encode())
    print("Verified 12 model states, pure/degraded statistics, one-sided scores, and 40 paired-source interval triplets.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("folder","base","features","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    compute(a.folder,a.base,a.features,a.output)
