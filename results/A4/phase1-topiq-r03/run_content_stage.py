"""Fit and lock Phase 1.4 content heads against the actual Phase 1.3 selected, frozen FR base.

Run fit, then report. --selection points to the completed phase13_status_both.json.
No Kodak outcomes or sealed test rows are inputs. The standard joint scorer is the one-sided logit hinge.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import rankdata
import torch

import fr_r03_content as fit
from receiver_coco_assets import atomic
from run_phase13 import parent_run

HERE=Path(__file__).resolve().parent
SEEDS=(20261120,20261121,20261122)
ARMS={"f0-archive":("f0","archive","tied"),"f1-archive":("f1","archive","tied"),
      "f1-spatial":("f1","spatial","tied"),"f1-spatial-inverse":("f1","spatial","inverse-spread")}
LEGACY_SHA="9eb1c7d49d384e62f5e99b913a3e2252d456bb57940cd9552ca5592d81fdca22"
LEGACY_BASE_SHA="5e85bb53f952b80e0ede2c36d1649eff474daa3631b64449179aef0883123ff3"
KEYS=("degraded_srcc","crop80_content_win","content_matched_gt_wrong","joint_matched_gt_wrong","joint_matched_gt_degraded",
      "joint_minus_base_pure_style_srcc","joint_minus_base_pure_style_plcc","joint_minus_base_pure_style_rmse",
      "content_matched_gt_degraded","base_pure_style_srcc","base_pure_style_plcc","base_pure_style_rmse",
      "joint_matched_pure_style_srcc","joint_matched_pure_style_plcc","joint_matched_pure_style_rmse",
      "unmodified_base_matched_gt_wrong","unmodified_base_matched_gt_degraded")


def require(ok,why):
    if not ok:raise ValueError(why)


def obj(path):
    return json.loads(Path(path).read_bytes())


def save(path,data):
    atomic(path,(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


def relative(path,folder):
    return Path(os.path.relpath(path,folder)).as_posix()


def selected_base(args):
    selection=obj(args.selection)
    require(selection.get("status")=="complete" and "fr" in selection["decisions"],"Missing completed Phase 1.3 FR decision")
    arm=selection["decisions"]["fr"]["selected"]; seed=SEEDS[0]
    root=(parent_run(args.parents,"fr",seed) if arm=="phase12" else args.phase13_runs/f"fr-{arm}-s{seed}").resolve()
    report=obj(root/"dev_report.json");p=obj(root/"protocol.json"); ckpt=root/"best.pt"
    require(report["protocol"]==p and report["mode"]=="fr" and p["seed"]==seed and p["reference_rank_weight"]==.05
            and p["variant"]=="mid-bridge" and p["gate_init"]=="kadid","Different FR style protocol")
    require(report["checkpoint_sha256"]==fit.digest(ckpt) and fit.digest(root/"dev_predictions.csv")==report["dev_predictions_sha256"],
            "Selected style weights or predictions have changed")
    t=report["dev_reference_tiers"]
    require(t["status"]=="complete" and t["n"]==429 and fit.digest(root/"dev_reference_tiers.csv")==t["csv_sha256"],
            "Need full archived three-tier development predictions for the exact selected style base")
    return root,dict(phase13_selection_sha256=fit.digest(args.selection),configuration=arm,seed=seed,
                     checkpoint_sha256=report["checkpoint_sha256"],protocol_sha256=fit.digest(root/"protocol.json"),
                     dev_report_sha256=fit.digest(root/"dev_report.json"),dev_predictions_sha256=report["dev_predictions_sha256"],
                     dev_three_tier_sha256=t["csv_sha256"],reference_rank_weight=.05)


def fit_all(args):
    root,base=selected_base(args)
    args.output.mkdir(parents=True,exist_ok=True)
    for name in args.arms:
        selected,teacher,strength=ARMS[name]
        entry=([str(HERE/"fit_spatial_increments.py")] if teacher=="spatial"
               else [str(HERE/"fr_r03_content.py"),"fit","--features",selected,"--teacher","archive"])
        command=[sys.executable,"-B",*entry,"--base-run",str(root),
                 "--train-features",str(args.features/"train_features.npz"),"--dev-features",str(args.features/"dev_features.npz"),
                 "--strength",strength,"--device",args.device,
                 "--seeds",*map(str,SEEDS),"--threads",str(args.threads),"--bootstrap-samples","2000","--output",str(args.output/name)]
        print("Fitting",name,flush=True)
        subprocess.run(command,check=True,env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
        require(obj(args.output/name/"fit_report.json")["protocol"]["base"]["checkpoint_sha256"]==base["checkpoint_sha256"],
                "Wrong base used by content trainer")


def source_scores(v,y,g,idx):
    from topiq_evaluate import column_correlations
    # v contains content [n,4], joint [n,3,10], immutable style [n,3,10].
    c,j,s=v
    c,j,s=c[idx],j[idx],s[idx]
    labels=y[idx]; archived=g[idx]
    rank=rankdata(labels,axis=0)
    def measures(x):
        return np.array([column_correlations(rankdata(x,axis=0),rank).mean(),
                         column_correlations(x,labels).mean(),np.sqrt(np.mean((x-labels)**2,axis=0)).mean()])
    dg=column_correlations(rankdata(c[:,2:3],axis=0),rankdata(archived[:,None],axis=0))[0]
    combined,base=measures(j[:,0]),measures(s[:,0])
    return np.asarray([dg,(c[:,0]>c[:,3]).mean(),(c[:,0]>c[:,1]).mean(),(j[:,0]>j[:,1]).mean(),
                       (j[:,0]>j[:,2]).mean(),*(combined-base),(c[:,0]>c[:,2]).mean(),*base,*combined,
                       (s[:,0]>s[:,1]).mean(),(s[:,0]>s[:,2]).mean()])


def load_panel(path, ids, groups, pairs, styles):
    records=list(csv.DictReader(path.open(encoding="utf-8-sig",newline="")))
    index={(r["image_id"],r["tier"]):r for r in records}
    expected={(k,t) for k in ids for t in fit.TIERS["dev"]}
    require(len(records)==len(index) and set(index)==expected,"Incomplete content output grid")
    style=[];joint=[];content=[]
    for k,group,pair in zip(ids,groups,pairs,strict=True):
        rows=[index[k,t] for t in fit.TIERS["dev"]]
        for r,t in zip(rows,fit.TIERS["dev"],strict=True):
            require(group==r["group"] and r["reference_sha256"]==fit.reference_hash(pair,t),"Reference/ID mismatch")
        content.append([float(r["content_score"]) for r in rows])
        style.append([[float(r["style_"+s]) for s in styles] for r in rows[:3]])
        joint.append([[float(r["joint_"+s]) for s in styles] for r in rows[:3]])
    out=(np.array(content),np.array(joint),np.array(style))
    require(all(np.isfinite(a).all() and a.min()>=0 and a.max()<=1 for a in out),"Invalid content output values")
    return out


def record_stats(points,samples):
    out={}
    for i,k in enumerate(KEYS):
        v=samples[:,i];v=v[np.isfinite(v)]
        point=points[:,i]
        out[k]=dict(mean=float(point.mean()) if np.isfinite(point).all() else None,
                    seed_sd=float(np.std(point,ddof=1)) if len(point)>1 and np.isfinite(point).all() else None,
                    interval95=np.quantile(v,[.025,.975]).tolist() if len(v)>1 else None,valid_draws=len(v))
    return out


def signs(arm):
    return (arm["degraded_srcc"]>=.45,arm["joint_minus_base_pure_style_srcc"]>=-.002,arm["joint_matched_gt_wrong"]>=.90)


def save_csv(path,rows):
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,stream.getvalue().encode())


def profile_diagnostics(out,panels,legacy,truth,archived,authors,samples,anchors,alphas):
    """Primary seed. Separate ten score outputs over every image from observed author subsets."""
    from topiq_evaluate import column_correlations
    c,j,s=panels
    n=len(c)
    def measures(ix):
        y=truth[ix]; rank=rankdata(y,axis=0)
        def per_profile(x):
            return np.stack((column_correlations(rankdata(x,axis=0),rank),
                             column_correlations(x,y),np.sqrt(np.mean((x-y)**2,axis=0))))
        joint,base=per_profile(j[ix,0]),per_profile(s[ix,0])
        jw=(j[ix,0]>j[ix,1]).mean(axis=0);bw=(s[ix,0]>s[ix,1]).mean(axis=0)
        jd=(j[ix,0]>j[ix,2]).mean(axis=0);bd=(s[ix,0]>s[ix,2]).mean(axis=0)
        return np.vstack((joint,base,joint-base,jw,bw,jw-bw,jd,bd,jd-bd))
    names=[f"{scope}_{metric}" for scope in ("joint","frozen_style","joint_minus_frozen")
           for metric in ("srcc","plcc","rmse")]
    names+=["joint_matched_gt_wrong","style_matched_gt_wrong","joint_minus_style_matched_gt_wrong",
            "joint_matched_gt_degraded","style_matched_gt_degraded","joint_minus_style_matched_gt_degraded"]
    full=measures(np.arange(n)); draws=np.stack([measures(ix) for ix in samples])
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    profile=[]
    for i,style in enumerate(fit.STYLES):
        record=dict(profile=style,n=n,source_groups=267,seed=SEEDS[0],train_anchor=anchors[i],alpha=alphas[i])
        for k,name in enumerate(names):
            record[name]=full[k,i];record[name+"_lo95"]=lo[k,i];record[name+"_hi95"]=hi[k,i]
        profile.append(record)
    save_csv(out/"fr_content_profiles.csv",profile)
    author=[]
    for name in sorted(set(authors)):
        ix=np.flatnonzero(authors==name)
        x=c[ix]
        old=legacy[0][ix]
        before,after=fit.scalar_metrics(old[:,2],archived[ix,2]),fit.scalar_metrics(x[:,2],archived[ix,2])
        author.append(dict(author_style=name,n=len(ix),part_of_project_ten=name in fit.STYLES,
                    archive_matched_mean=float(archived[ix,0].mean()),
                    r02_matched_mean=old[:,0].mean(),r03_matched_mean=x[:,0].mean(),matched_mean_r03_minus_r02=(x[:,0]-old[:,0]).mean(),
                    r02_degraded_srcc=before["srcc"],r03_degraded_srcc=after["srcc"],
                    r03_matched_gt_wrong=(x[:,0]>x[:,1]).mean(),r03_matched_gt_degraded=(x[:,0]>x[:,2]).mean(),
                    r03_matched_gt_crop80=(x[:,0]>x[:,3]).mean()))
    save_csv(out/"fr_content_author_groups.csv",author)
    return {name:fit.digest(out/name) for name in ("fr_content_profiles.csv","fr_content_author_groups.csv")}


def report(args):
    base_path,base=selected_base(args)
    out=args.output.resolve()
    recs={name:obj(out/name/"fit_report.json") for name in ARMS}
    from types import SimpleNamespace
    inp=SimpleNamespace(manifest=HERE/"train_dev.json",ratings=fit.LEGACY/"data"/fit.RATINGS_FILE,
                        archive=fit.ARCHIVE_ROOT,base_run=base_path)
    rows,pairs,truth,base_style,_,manifest_sha=fit.inputs(inp)
    ids=[p.id for p in pairs["dev"]];groups=[p.group for p in pairs["dev"]]
    ordered=[np.flatnonzero(np.array(groups)==g) for g in sorted(set(groups))]
    archived=np.array([p.content[2] for p in pairs["dev"]])
    require(len(ordered)==267 and len(ids)==429 and base_style.shape==(429,3,10),"Wrong development universe")
    control=fit.REPO/"results-fr-r02/fit/a05.csv"
    legacy_joint,legacy_content,sha=fit.read_tier_scores(control,ids,fit.archive_index(pairs["dev"]))
    require(sha==LEGACY_SHA,"R02 baseline changed")
    old_style,_,old_style_sha=fit.read_tier_scores(control.with_name("original.csv"),ids,fit.archive_index(pairs["dev"]))
    require(old_style_sha==LEGACY_BASE_SHA,"R02 frozen R01 FR style base changed")
    legacy=(np.column_stack((legacy_content.T,np.full(len(ids),np.nan))),
            legacy_joint.transpose(1,0,2),old_style.transpose(1,0,2))
    packed={};train_feature_sha=set();dev_feature_sha=set()
    for name,rec in recs.items():
        cfg=rec["protocol"]
        require(cfg["base"]["checkpoint_sha256"]==base["checkpoint_sha256"] and cfg["base"]["three_tier_style_sha256"]==base["dev_three_tier_sha256"] and
                cfg["configuration"]["seeds"]==list(SEEDS) and rec["frozen_seed"]==SEEDS[0],"Fit candidate uses another base or training replication")
        require(all(fit.digest(out/name/f)==h for f,h in rec["outputs_sha256"].items()),f"Head or seed records changed: {name}")
        train_feature_sha.add(cfg["train_features"]["sha256"]);dev_feature_sha.add(cfg["dev_features"]["sha256"])
        packed[name]=[]
        for seed in SEEDS:
            v=load_panel(out/name/f"dev_predictions_seed-{seed}.csv",ids,groups,pairs["dev"],fit.STYLES)
            require(np.max(np.abs(v[2]-base_style))<1e-10,"Style axis changed between candidates")
            packed[name].append(v)
    require(len(train_feature_sha)==len(dev_feature_sha)==1,"Candidate training features or development inputs differ")
    rng=np.random.default_rng(SEEDS[0])
    samples=[np.concatenate([ordered[i] for i in rng.integers(len(ordered),size=len(ordered))]) for _ in range(2000)]
    full=np.arange(len(ids))
    vals={};boot={}
    for name,states in [("r02", [legacy]),*packed.items()]:
        print("Development source intervals",name,flush=True)
        vals[name]=np.stack([source_scores(v,truth,archived,full) for v in states])
        boot[name]=np.stack([[source_scores(v,truth,archived,s) for s in samples] for v in states])
        if name=="r02":
            # No crop80 output exists in this archived Omni R02 file.
            vals[name][:,1]=np.nan;boot[name][:,:,1]=np.nan
    results={};ranking=[]
    for name in ARMS:
        pt=vals[name];dr=boot[name];mean=pt.mean(axis=0)
        record=dict(absolute=record_stats(pt,dr.mean(axis=0)),
                    minus_r02=record_stats(pt-vals["r02"],(dr-boot["r02"]).mean(axis=0)),
                    minus_paired_seed_f0=record_stats(pt-vals["f0-archive"],(dr-boot["f0-archive"]).mean(axis=0)),
                    seed20=record_stats(pt[:1],dr[0]),strong_baseline_r02_style_note="Joint/FR differences vs historical head also change the style base.")
        points=dict(zip(KEYS,mean,strict=True)); primary=dict(zip(KEYS,pt[0],strict=True))
        record["criteria"]={"three_seed_mean":list(map(bool,signs(points))),"fixed_primary_seed":list(map(bool,signs(primary)))}
        record["ready_for_freeze"]=all(signs(points)) and all(signs(primary))
        results[name]=record
        # Cross-family comparison uses the same archived dependent target, and never uses COCO.
        ranking.append((record["ready_for_freeze"],float(mean[0]),float(mean[1]),float(mean[3]),name))
    _,_,_,_,chosen=max(ranking)
    eligible=results[chosen]["ready_for_freeze"]
    head_path=out/chosen/"fr_r03_content_head.pt";saved=torch.load(head_path,weights_only=True,map_location="cpu")
    anchors=saved["head"]["anchors"].float().tolist();alphas=saved["head"]["alphas"].float().tolist()
    diag=profile_diagnostics(out,packed[chosen][0],legacy,truth,np.asarray([p.content for p in pairs["dev"]]),
                             np.asarray([r["author_style"] for r in rows["dev"]]),samples,anchors,alphas)
    coef={"style_order":list(fit.STYLES),"tau":anchors,"alpha":alphas};coef_sha=hashlib.sha256(fit.canonical_bytes(coef)).hexdigest()
    contract=dict(schema="style-topiq-fr-content-freeze-1",status="development_pass" if eligible else "development_gate_failed",
                  selected_configuration=chosen,style_base=base,style_checkpoint_path=relative(base_path/"best.pt",out),
                  head_path=relative(head_path,out),head_sha256=fit.digest(head_path),head_seed=SEEDS[0],feature_set=saved["feature_set"],
                  feature_names=saved["feature_names"],feature_backbone_sha256=saved["backbone_sha256"],coefficients=coef,
                  coefficients_sha256=coef_sha,anchors_sha256=hashlib.sha256(np.asarray(anchors,dtype="<f4").tobytes()).hexdigest(),
                  alphas_sha256=hashlib.sha256(np.asarray(alphas,dtype="<f4").tobytes()).hexdigest(),
                  single_array_sha256_encoding="contiguous little-endian float32 in style_order",
                  manifest_sha256=manifest_sha,train_features_sha256=next(iter(train_feature_sha)),
                  dev_features_sha256=next(iter(dev_feature_sha)),decision_data="Omni train/dev only",receiver_calibration="none",
                  gates={"degraded_archive_srcc_min":.45,"max_joint_minus_base_pure_srcc_drop":.002,
                         "joint_matched_gt_mismatched_min":.90,"crop80_reported":True},
                  inference={"pure_style":"10 probabilities produced by frozen FR base","content":"one value from frozen content head",
                             "joint":"optional per-profile one-sided logit penalty"})
    save(out/"fr_content_freeze.json",contract)
    provenance=dict(schema="phase14-content-comparison-1",unit="267 paired whole source groups",samples=2000,
        bootstrap_seed=SEEDS[0],seed_order=list(SEEDS),source_ci="common draws, seed-wise statistic then average, conditional on fitted weights",
        selection_rule="Meet three thresholds for fixed seed and seed mean; then maximize mean degraded SRCC, crop80 content win, joint cross-source win.",
        archived_comparison_sha256=LEGACY_SHA,archived_r02_style_base_predictions_sha256=LEGACY_BASE_SHA,
        within_method_delta="Each joint-minus-base metric uses that method's own unmodified style base.",
        base=base,train_features_sha256=next(iter(train_feature_sha)),
        dev_features_sha256=next(iter(dev_feature_sha)),manifest_sha256=manifest_sha,
        fit_report_sha256={n:fit.digest(out/n/"fit_report.json") for n in ARMS},freeze_sha256=fit.digest(out/"fr_content_freeze.json"),
        script_sha256=fit.digest(Path(__file__)),diagnostic_sha256=diag,
        summary=results,r02_absolute=record_stats(vals["r02"],boot["r02"][0]))
    save(out/"paired_content_dev.json",provenance)
    md=["# FR 内容头开发集验证","",f"冻结风格基座来自阶段 1.3 选定的 `{base['configuration']}`，参考排序项权重为 0.05。"
        "开发集共有 429 张、267 个来源组。所有候选保留相同十个风格输出，另输出一个内容分。","",
        "| 候选 | 降质内容 SRCC | 完整图胜 crop80 | 联合分正确胜错配 | 联合分减基座纯风格 SRCC | 三种子及主种子达标 |",
        "| --- | ---: | ---: | ---: | ---: | --- |"]
    for n,r in results.items():
        def value(k):
            a=r["absolute"][k];lo,hi=a["interval95"];return f"{a['mean']:.5f} [{lo:.5f}, {hi:.5f}]"
        md.append("| "+" | ".join([n,*[value(k) for k in (KEYS[0],KEYS[1],KEYS[3],KEYS[5])],"是" if r["ready_for_freeze"] else "否"])+" |")
    md+=["",f"按预定顺序选出的候选为 `{chosen}`，其开发门槛状态为 `{contract['status']}`。"
         "表中区间按整组来源重采样 2,000 次，每次先算各种子结果再取均值。"
         "训练集匹配内容分提供按风格的锚点，联合分仅对低于相应锚点的内容分施加扣分。"
         "各画像纯风格指标、按种子结果及权重见对应候选目录。","",
         "COCO 接收域的 12 张源图均已核对，232 份历史解码结果缺失，无法拟合接收域校准。独立真人盲选仍待收集。当前阶段的决策仅使用 Omni 训练及开发数据。",
         "","固定主种子的十画像各用全部 429 张图计算分数和来源组区间。按实际作者风格分组的内容结果另外列出，样本数因组而异。",
         "","[开发集差值和来源组区间](paired_content_dev.json) · [权重与推理约定](fr_content_freeze.json) · "
         "[逐画像指标](fr_content_profiles.csv) · [逐作者风格内容分](fr_content_author_groups.csv)",""]
    atomic(out/"content_dev_report.md","\n".join(md).encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","report"))
    for name in ("parents","phase13-runs","selection","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--features",type=Path,help="Directory with complete train_features and dev_features")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--device",default="cpu")
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    if args.action=="fit":
        if not args.features:p.error("fit requires --features")
        fit_all(args)
    else:report(args)
