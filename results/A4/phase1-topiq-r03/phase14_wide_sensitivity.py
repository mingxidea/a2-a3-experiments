"""Fixed-seed dev-only sensitivity of the frozen FR content penalty to the C1 wide style head."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

import fit_isolated_inputs as isolated
import fr_r03_content as fit
import prepare_dev_tiers
import run_phase13 as phase
from verify_content_delivery import read_outputs


NAMES=("pure_style_srcc","joint_vs_pure_style_srcc","joint_vs_archived_joint_srcc","raw_matched_gt_wrong",
       "raw_matched_gt_degraded","joint_matched_gt_wrong","joint_matched_gt_degraded")
SEED=20261120


def checked_file(path,expected):
    actual=fit.digest(path)
    isolated.require(actual==expected,f"Source digest differs for {path}")
    return actual


def raw_scores(directory,dev,records,labels,manifest_sha):
    report=json.loads((directory/"dev_report.json").read_bytes())
    ids=[r.id for r in records]
    isolated.require(report["mode"]=="fr" and report["seed"]==SEED and report["protocol"]["styles"]==list(fit.STYLES)
                     and report["protocol"]["reference_rank_weight"]==.05,"Unexpected style base or seed")
    checkpoint=checked_file(directory/"best.pt",report["checkpoint_sha256"])
    score=directory/"dev_predictions.csv"
    score_sha=checked_file(score,report["dev_predictions_sha256"])
    main=fit.load_run(directory,"fr",ids,labels,manifest_sha).predictions
    wrong,_=fit.prediction_matrix(score,score.read_bytes(),ids,baseline=False,mismatch_rows={r["id"]:r for r in dev})
    with score.open(encoding="utf-8-sig",newline="") as f:
        cross={r["image_id"]:r["mismatch_reference_id"] for r in csv.DictReader(f)}
    isolated.require(all(cross[r.id]==r.mismatched_id for r in records),"Different mismatched-reference map")
    tiers=directory/"dev_reference_tiers.csv"
    tier_sha=checked_file(tiers,report["dev_reference_tiers"]["csv_sha256"])
    rr,_,_ = fit.read_tier_scores(tiers,ids,fit.archive_index(records))
    isolated.require(np.allclose(rr[:2],np.stack((main,wrong)),rtol=0,atol=2e-5),"Different raw tier logits")
    # The locked content stage uses the primary dev forward for matched and wrong,
    # and the archived tier forward for the physically degraded reference.
    raw=np.stack((main,wrong,rr[2]),axis=1)
    return raw,dict(checkpoint_sha256=checkpoint,predictions_sha256=score_sha,tiers_sha256=tier_sha,
                    report_sha256=fit.digest(directory/"dev_report.json"),protocol_sha256=fit.digest(directory/"protocol.json"))


def measure(preds,truth,archived,ix):
    pure=rankdata(truth[ix],axis=0); legacy=rankdata(archived[ix],axis=0)
    def corr(x,y):
        return float(fit.column_correlations(rankdata(x,axis=0),y).mean())
    estimates=[]
    for raw,joint in preds:
        r,j=raw[ix],joint[ix]
        estimates.append([corr(r[:,0],pure),corr(j[:,0],pure),corr(j[:,0],legacy),
                *((v[:,0]>v[:,t]).mean() for v in (r,j) for t in (1,2))])
    return np.asarray(estimates)


def compare(preds,truth,archived,groups,samples):
    all_ix=np.arange(len(truth)); exact=measure(preds,truth,archived,all_ix)
    buckets=[np.flatnonzero(groups==g) for g in sorted(set(groups))]
    isolated.require(len(buckets)==267 and len(all_ix)==429,"Invalid bootstrap roster")
    rng=np.random.default_rng(SEED)
    draws=np.empty((samples,2,len(NAMES)))
    for i in range(samples):
        indexes=np.concatenate([buckets[k] for k in rng.integers(len(buckets),size=len(buckets))])
        draws[i]=measure(preds,truth,archived,indexes)
    result={}
    for label,pt,ds in (("deployment",exact[0],draws[:,0]),("wide",exact[1],draws[:,1]),
                        ("wide_minus_deployment",exact[1]-exact[0],draws[:,1]-draws[:,0])):
        bounds=np.quantile(ds,[.025,.975],axis=0)
        result[label]={k:dict(point=float(pt[i]),interval_95=bounds[:,i].tolist()) for i,k in enumerate(NAMES)}
    return result


def main(a):
    torch.set_num_threads(2)
    config=json.loads(a.selection.read_bytes())
    if config.get("status")=="complete":
        name=config["decisions"]["fr"]["selected"]
        deploy=phase.parent_run(a.parents,"fr",SEED) if name=="phase12" else a.runs/f"fr-{name}-s{SEED}"
        fr=dict(configuration=name,deployment_checkpoint_sha256=json.loads((deploy/"dev_report.json").read_bytes())["checkpoint_sha256"])
    else:
        fr=config["representatives"]["fr"]
        isolated.require(config["partial"] is False and fr["deployment_seed"]==SEED and config["deployment_seed"]==SEED,
                         "Need the locked Phase 1.3 deployment representative")
        deploy=(a.parents if fr["root"]=="phase12_parents" else a.runs)/Path(fr["deployment_path"]).parent
    wide=phase.candidate_path(a.runs,"fr",phase.Arm(head="wide"),SEED)
    manifest=a.manifest
    rows=isolated.roster(manifest)
    ids,truth=isolated.labels(rows,a.labels)
    records,archive_path=prepare_dev_tiers.dev_records(a.repo,manifest)
    records=sorted(records,key=lambda row:row.id)
    isolated.require(ids==[r.id for r in records] and ids==[r["id"] for r in rows["dev"]],"Mismatched ID ordering")
    groups=np.array([r.group for r in records])
    source,alternative=[raw_scores(p,rows["dev"],records,truth,phase.MANIFEST) for p in (deploy,wide)]
    freeze_path=a.content/"fr_content_freeze.json"
    freeze=json.loads(freeze_path.read_bytes()); paired=a.content/"paired_content_dev.json"
    features=a.dev_features or manifest.parent/"phase14/anchored-features/dev_features.npz"
    feature_sha=checked_file(features,freeze["dev_features_sha256"])
    # Calibration used the exact archived values stored by the feature extractor,
    # including its float conversion. Preserve that precision for the legacy target.
    with np.load(features,allow_pickle=False) as panel:
        keys=list(zip(panel["id"].tolist(),panel["tier"].tolist(),strict=True))
        index={key:i for i,key in enumerate(keys)}
        isolated.require(len(keys)==len(index)==429*4,"Wrong feature-panel keys")
        which=[index[i,"matched"] for i in ids]
        archived_content=panel["archived_c"][which].astype(np.float64)
        isolated.require(np.array_equal(panel["group"][which],groups)
                and np.array_equal(panel["ref_sha256"][which],[r.matched_sha256 for r in records])
                and np.allclose(archived_content,[r.content[0] for r in records],atol=1e-6,rtol=0),
                "Historical joint target does not match the fixed archived reference")
    archived=np.maximum(truth,1e-6)**.6*np.maximum(archived_content[:,None],1e-6)**.4
    lock=json.loads(paired.read_bytes())
    if config.get("status")=="complete":
        checked_file(a.selection,freeze["style_base"]["phase13_selection_sha256"])
    chosen=freeze["selected_configuration"]
    bundle=a.content/chosen
    report_file=bundle/"fit_report.json"; report=json.loads(report_file.read_bytes())
    seed_file=bundle/f"dev_seed-{SEED}.json"; seed_report=json.loads(seed_file.read_bytes())["metrics"]
    coefs=freeze["coefficients"]
    isolated.require(lock["freeze_sha256"]==fit.digest(freeze_path) and lock["fit_report_sha256"][chosen]==fit.digest(report_file)
          and freeze["manifest_sha256"]==phase.MANIFEST and freeze["head_seed"]==SEED==report["frozen_seed"]
          and source[1]["checkpoint_sha256"]==fr["deployment_checkpoint_sha256"]==freeze["style_base"]["checkpoint_sha256"]
          and freeze["style_base"]["dev_three_tier_sha256"]==source[1]["tiers_sha256"]
          and freeze["style_base"]["configuration"]==fr["configuration"] and freeze["style_base"]["seed"]==SEED
          and freeze["style_base"]["dev_predictions_sha256"]==source[1]["predictions_sha256"]
          and freeze["style_base"]["protocol_sha256"]==source[1]["protocol_sha256"]
          and freeze["style_base"]["dev_report_sha256"]==source[1]["report_sha256"]
          and report["protocol"]["base"]["checkpoint_sha256"]==source[1]["checkpoint_sha256"]
          and alternative[1]["checkpoint_sha256"]!=source[1]["checkpoint_sha256"]
          and coefs["style_order"]==list(fit.STYLES)
          and hashlib.sha256(fit.canonical_bytes(coefs)).hexdigest()==freeze["coefficients_sha256"],"Frozen contract mismatch")
    checked_file(seed_file,report["outputs_sha256"][seed_file.name])
    head=bundle/"fr_r03_content_head.pt"
    checked_file(head,freeze["head_sha256"])
    stored=torch.load(head,map_location="cpu",weights_only=True)
    isolated.require(stored["seed"]==SEED and stored["style_checkpoint_sha256"]==source[1]["checkpoint_sha256"]
            and stored["protocol_sha256"]==report["protocol_sha256"],"Content checkpoint is bound to a different base")
    tau,alpha=(stored["head"][key].detach().cpu().float() for key in ("anchors","alphas"))
    for name,field,v in (("tau","anchors_sha256",tau),("alpha","alphas_sha256",alpha)):
        isolated.require(coefs[name]==v.tolist() and hashlib.sha256(v.numpy().astype("<f4").tobytes()).hexdigest()==freeze[field],
                         f"Different locked {name}")
    official=bundle/f"dev_predictions_seed-{SEED}.csv"
    official_sha=checked_file(official,report["outputs_sha256"][official.name])
    c,raw_check,expected=read_outputs(official,records,source[0])
    c=np.asarray(c[:,:3],dtype=np.float32)
    with torch.inference_mode():
        joint=fit.hinge(torch.from_numpy(raw_check),torch.from_numpy(c),tau,alpha).numpy()
    err=float(np.abs(joint-expected).max())
    if err>1e-12:
        raise ValueError(f"The frozen deployment joint did not replay; maximum absolute difference {err}")
    with torch.inference_mode():
        alt=fit.hinge(torch.from_numpy(alternative[0]),torch.from_numpy(c),tau,alpha).numpy()
    points=compare([(source[0],joint),(alternative[0],alt)],truth,archived,groups,a.samples)
    expected_metrics=(seed_report["style_metrics"]["macro"]["srcc"],seed_report["joint_against_pure_style"]["macro"]["srcc"],
        seed_report["joint_against_archived_joint_label"]["macro"]["srcc"],seed_report["base_matched_gt_wrong"]["win_rate"],
        seed_report["base_matched_gt_degraded"]["win_rate"],seed_report["joint_matched_gt_wrong"]["win_rate"],
        seed_report["joint_matched_gt_degraded"]["win_rate"])
    if any(abs(points["deployment"][k]["point"]-v)>1e-10 for k,v in zip(NAMES,expected_metrics)):
        raise ValueError("Reference deployment statistics differ from the frozen seed report")
    info=dict(schema="phase14-dev-wide-fixed-penalty-1",seed=SEED,n=429,groups=267,bootstrap_samples=a.samples,
              bootstrap_seed=SEED,primary_joint_replay_max_abs_error=err,labels="calibrated ten preferences",
              archived_joint_label="max(style,1e-6)^0.6 * max(archived matched content,1e-6)^0.4",
              selection_scope="after lock; one fixed seed, same content, same per-profile penalty; no refitting",
              selection_sha256=fit.digest(a.selection),style_checkpoints={"deployment":source[1],"wide":alternative[1]},
              official_style_selection_sha256=freeze["style_base"]["phase13_selection_sha256"],
              scope=a.scope,content_freeze_status=freeze["status"],content_configuration=chosen,
              candidate_gate_results={k:v["ready_for_freeze"] for k,v in lock["summary"].items()},
              content_freeze_sha256=fit.digest(freeze_path),head_sha256=fit.digest(head),
              fit_report_sha256=fit.digest(report_file),paired_content_dev_sha256=fit.digest(paired),
              archive_dev_pairs_sha256=fit.digest(archive_path),dev_features_sha256=feature_sha,
              manifest_sha256=phase.MANIFEST,labels_sha256=fit.digest(a.labels),
              seed_report_sha256=fit.digest(seed_file),official_predictions_sha256=official_sha,
              content_first_three_sha256=hashlib.sha256(c.astype("<f4").tobytes()).hexdigest(),coefficients=coefs,
              coefficients_sha256=freeze["coefficients_sha256"],anchors_sha256=freeze["anchors_sha256"],
              alphas_sha256=freeze["alphas_sha256"],hinge_source_sha256=fit.digest(Path(fit.__file__)),
              script_sha256=fit.digest(Path(__file__)),metrics=points)
    a.output.mkdir(parents=True,exist_ok=True)
    phase.save_json(a.output/"wide_sensitivity.json",info)
    names=("匹配图纯风格 SRCC","惩罚后对纯风格标签 SRCC","惩罚后对历史联合标签 SRCC","原始匹配胜过错配",
           "原始匹配胜过降质","惩罚后匹配胜过错配","惩罚后匹配胜过降质")
    cohort="核心四组" if a.scope=="core-four" else "最终内容轴"
    gate="通过开发门槛" if freeze["status"]=="development_pass" else "未通过开发门槛"
    lines=["# FR 宽头的固定内容轴敏感性","",f"本次读取{cohort}的固定方案 `{chosen}`，该内容方案{gate}。","",
        f"使用同一批 429 张开发图，固定风格和内容种子 {SEED}，内容分、十个锚点和十个惩罚强度逐项沿用冻结模型。"
        f"主模型三档共 12,870 个联合分的最大回放偏差为 {err:.3g}。","",
        "|读数|部署 FR|C1 宽头|宽头减部署|267 来源组配对 95% 区间|","|---|---:|---:|---:|---:|"]
    for ix,(k,n) in enumerate(zip(NAMES,names)):
        change=points["wide_minus_deployment"][k];scale=100 if ix>=3 else 1;unit=" 个百分点" if ix>=3 else ""
        left,right=change["interval_95"]
        score=lambda model: f"{points[model][k]['point']*scale:.2f}%" if ix>=3 else f"{points[model][k]['point']:.5f}"
        lines.append(f"|{n}|{score('deployment')}|{score('wide')}|{change['point']*scale:+.4f}{unit}|[{left*scale:+.4f}, {right*scale:+.4f}]|")
    lines+=["","每个目标图和画像的严格胜出计入分子，平分留在分母。区间按来源组重采样并固定训练种子。"
            f"数值、标签、权重与系数的 SHA-256 详见[回执](wide_sensitivity.json)。"]
    (a.output/"wide_sensitivity.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"joint_replay_error":err,"result_sha256":fit.digest(a.output/"wide_sensitivity.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","manifest","labels","parents","runs","selection","content","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--dev-features",type=Path,help="frozen dev_features.npz for the archived joint label")
    p.add_argument("--scope",choices=("core-four","final"),default="core-four")
    p.add_argument("--samples",type=int,default=2000)
    args=p.parse_args()
    if args.samples<2:
        p.error("at least two paired bootstrap draws required")
    main(args)
