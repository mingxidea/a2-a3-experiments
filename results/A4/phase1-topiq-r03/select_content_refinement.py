"""Compare one within-degraded ranking refinement to the four fixed Omni development heads.

Run after training: python select_content_refinement.py --phase-root results/A4/phase1-topiq-r03
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata
import torch

import fit_isolated_inputs as isolated
import fr_r03_content as fit
from fr_r03_features import F0_NAMES, F1_NAMES
import run_content_stage as core
from topiq_evaluate import column_correlations


CORE_FREEZE = "6a22361354c9f4f7e2ebd1c1067885da694d2c95ad572d80ad8a6f9d84dfee43"
CORE_PAIRED = "b8da99494d4828e3de859b69f7324688ff54be44c7ac02ba20964020069811f0"
EXTENSION = "within-degraded"
KEYS = ("degraded_srcc","crop80_content_win","joint_matched_gt_wrong","joint_minus_base_pure_style_srcc")
SCOPES = ("fixed_primary_seed","three_seed_mean")
DRAWS = 2000


def add_file(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        temp.write(data)
        staging = Path(temp.name)
    try:
        try:
            os.link(staging,path)
        except FileExistsError:
            core.require(path.read_bytes()==data, f"Existing final artifact differs: {path}")
    finally:
        staging.unlink(missing_ok=True)


def encoded(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()


def file_entry(path, out):
    return {"path":core.relative(path,out),"sha256":fit.digest(path)}


def checked_family(directory, contract, ids, groups, pairs, frozen_style):
    rec = core.obj(directory/"fit_report.json")
    cfg = rec["protocol"]
    base = contract["style_base"]
    core.require(rec["frozen_seed"]==core.SEEDS[0] and cfg["configuration"]["seeds"]==list(core.SEEDS)
                 and rec["protocol_sha256"]==hashlib.sha256(fit.canonical_bytes(cfg)).hexdigest()
                 and cfg["base"]["checkpoint_sha256"]==base["checkpoint_sha256"]
                 and cfg["base"]["three_tier_style_sha256"]==base["dev_three_tier_sha256"]
                 and all(cfg[k]["sha256"]==contract[k+"_sha256"] for k in ("train_features","dev_features")),
                 f"{directory.name} differs in training seeds, protocol, feature panels or frozen FR")
    files = {"fr_r03_content_head.pt",*(f"{prefix}{s}.{ext}" for s in core.SEEDS
             for prefix,ext in (("seed-","pt"),("dev_seed-","json"),("dev_predictions_seed-","csv")))}
    outputs = rec["outputs_sha256"]
    core.require(files<=outputs.keys() and all(Path(f).name==f and fit.digest(directory/f)==h for f,h in outputs.items())
                 and outputs["fr_r03_content_head.pt"]==outputs[f"seed-{core.SEEDS[0]}.pt"],
                 f"{directory.name} is missing a seed artifact or its original bytes changed")
    panels,primary = [],None
    for seed in core.SEEDS:
        state = torch.load(directory/f"seed-{seed}.pt",map_location="cpu",weights_only=True)
        names = {"f0":F0_NAMES,"f1":F1_NAMES}[state["feature_set"]]
        core.require(state["schema"]==fit.SCHEMA and state["seed"]==seed and state["styles"]==list(fit.STYLES)
                     and state["feature_names"]==list(names) and state["backbone_sha256"]==contract["feature_backbone_sha256"]
                     and state["style_checkpoint_sha256"]==base["checkpoint_sha256"]
                     and state["protocol_sha256"]==rec["protocol_sha256"], f"{directory.name} checkpoint provenance differs")
        if directory.name in core.ARMS:
            core.require(state["feature_set"]==core.ARMS[directory.name][0],"Core feature family differs")
        panel = core.load_panel(directory/f"dev_predictions_seed-{seed}.csv",ids,groups,pairs,fit.STYLES)
        c,j,s = panel
        anchors,alphas = [state["head"][key].detach().cpu().numpy() for key in ("anchors","alphas")]
        core.require(anchors.shape==alphas.shape==(10,) and np.isfinite(anchors).all() and np.isfinite(alphas).all()
                     and np.all((anchors>=0)&(anchors<=1)) and (alphas>=0).all(), "Invalid frozen coefficients")
        with np.errstate(over="raise",invalid="raise"):
            penalty = alphas * np.maximum(0,anchors-c[:,:3,None])
            expected = s/(s+(1-s)*np.exp(penalty))
        core.require(np.max(np.abs(s-frozen_style))<1e-10 and np.max(np.abs(j-expected))<2e-6,
                     f"{directory.name}, {seed} changed the style axis or frozen one-sided score")
        panels.append(panel)
        if seed==core.SEEDS[0]:
            primary = state
    return panels,primary


def source_statistics(panels, truth, archived, indices):
    """Same tied-rank metrics as core.source_scores, shared ranks for immutable labels/base."""
    c,j,s = panels
    selections = j.shape[1]
    idx = indices
    rank_y = rankdata(truth[idx],axis=0)
    raw_srcc = column_correlations(rankdata(s[idx],axis=0),rank_y).mean()
    rankings = rankdata(j[idx,:,0,:].reshape(len(idx),-1),axis=0)
    joint_srcc = column_correlations(rankings,np.tile(rank_y,(1,selections))).reshape(selections,10).mean(axis=1)
    degraded = column_correlations(rankdata(c[idx,:,2],axis=0),rankdata(archived[idx,None],axis=0))
    return np.column_stack((degraded,(c[idx,:,0]>c[idx,:,3]).mean(axis=0),
                            (j[idx,:,0]>j[idx,:,1]).mean(axis=(0,2)),joint_srcc-raw_srcc))


def summarize(point, draws):
    out = {}
    for name,p,d in ((SCOPES[0],point[0],draws[:,0]),(SCOPES[1],point.mean(axis=0),draws.mean(axis=1))):
        out[name]={}
        for i,k in enumerate(KEYS):
            valid=d[np.isfinite(d[:,i]),i]
            out[name][k]={"mean":float(p[i]) if np.isfinite(p[i]) else None,
                          "interval95":np.quantile(valid,[.025,.975]).tolist() if len(valid)>1 else None,
                          "valid_draws":len(valid)}
    return out


def decide(summaries):
    criteria = {}
    full, refinement = True,True
    for scope in SCOPES:
        def value(name,key):
            return summaries[name][scope][key]["mean"]
        ext = {key:value(EXTENSION,key) for key in KEYS}
        best_name = max(core.ARMS,key=lambda n:value(n,"joint_matched_gt_wrong"))
        reference_win = value(best_name,"joint_matched_gt_wrong")
        gain = ext["degraded_srcc"]-value("f0-archive","degraded_srcc") if ext["degraded_srcc"] is not None else None
        # A constant score has undefined Spearman correlation and cannot satisfy a ranking gate.
        assessed = {k:(v if v is not None else -np.inf) for k,v in ext.items()}
        formal = list(map(bool,core.signs(assessed)))
        secondary = dict(degraded_gain_ge_002=gain is not None and gain>=.02,
                         matched_win_ge_best_core=ext["joint_matched_gt_wrong"]>=reference_win,
                         joint_style_delta_ge_minus_0002=assessed["joint_minus_base_pure_style_srcc"]>=-.002,
                         crop80_content_win_ge_090=ext["crop80_content_win"]>=.90)
        criteria[scope]=dict(formal={"degraded_srcc_ge_045":formal[0],"joint_style_delta_ge_minus_0002":formal[1],
                                     "joint_matched_win_ge_090":formal[2]}, alternative=secondary,
                             degraded_gain_over_core_f0=gain, best_core_joint_win=reference_win,best_core_joint_win_family=best_name)
        full = full and all(formal)
        refinement = refinement and all(secondary.values())
    selected = EXTENSION if full or refinement else "f0-archive"
    rule = "formal_targets" if full else "experimental_improvement" if refinement else "original_core_selection"
    return selected,"development_pass" if full else "development_gate_failed",rule,criteria


def run(phase, output):
    core_dir = phase/"phase14/fit"
    receipt_path = core_dir/"fr_content_freeze.json"
    paired_path = core_dir/"paired_content_dev.json"
    core.require(fit.digest(receipt_path)==CORE_FREEZE and fit.digest(paired_path)==CORE_PAIRED,
                 "Expected the original published four-family decision and comparisons")
    original,paired = core.obj(receipt_path),core.obj(paired_path)
    core.require(original["selected_configuration"]=="f0-archive" and original["status"]=="development_gate_failed"
                 and paired["freeze_sha256"]==CORE_FREEZE and not any(r["ready_for_freeze"] for r in paired["summary"].values()),
                 "The predeclared follow-up applies to the four originally unsuccessful heads")
    selection = phase/"phase13/runs/phase13_status_both.json"
    base_path,base = core.selected_base(SimpleNamespace(selection=selection,parents=phase/"runs",phase13_runs=phase/"phase13/runs"))
    core.require(base==original["style_base"]==paired["base"],"The frozen FR base or combined selection changed")
    inputs = SimpleNamespace(manifest=phase/"train_dev.json",ratings=phase/"phase14/dev_weighted_labels.csv",
                             archive=fit.ARCHIVE_ROOT,base_run=base_path)
    _, pairs,truth,style,_,manifest = isolated.inputs(inputs)
    pp = pairs["dev"]
    ids,groups = [r.id for r in pp],np.asarray([r.group for r in pp])
    archived = np.array([r.content[2] for r in pp])
    cluster = [np.flatnonzero(groups==g) for g in sorted(set(groups))]
    core.require(manifest==original["manifest_sha256"] and len(ids)==429 and len(cluster)==267,"Development roster differs")
    dirs = {n:core_dir/n for n in core.ARMS}
    dirs[EXTENSION] = phase/"phase14/rank-refinement"/EXTENSION
    for name in core.ARMS:
        core.require(fit.digest(dirs[name]/"fit_report.json")==paired["fit_report_sha256"][name],"Core fit report changed")
    states,all_panels = {},[]
    for name,directory in dirs.items():
        family,states[name]=checked_family(directory,original,ids,groups,pp,style)
        all_panels.extend(family)
    matrix = (np.stack([p[0] for p in all_panels],axis=1),np.stack([p[1] for p in all_panels],axis=1),style[:,0])
    n,seeds=len(dirs),len(core.SEEDS)
    points = source_statistics(matrix,truth,archived,np.arange(len(ids))).reshape(n,seeds,len(KEYS))
    # Independently replay the 267-group draws from the four-arm report, in its original order.
    rng=np.random.default_rng(core.SEEDS[0])
    draws = np.empty((DRAWS,n,seeds,len(KEYS)))
    for b in range(DRAWS):
        ix=np.concatenate([cluster[i] for i in rng.integers(len(cluster),size=len(cluster))])
        draws[b]=source_statistics(matrix,truth,archived,ix).reshape(n,seeds,len(KEYS))
    names=list(dirs)
    summaries={name:summarize(points[i],draws[:,i]) for i,name in enumerate(names)}
    for name in core.ARMS:
        for target,prior in zip(SCOPES,("seed20","absolute"),strict=True):
            for k in KEYS:
                actual,expected=summaries[name][target][k],paired["summary"][name][prior][k]
                core.require(np.allclose([actual["mean"],*actual["interval95"]],[expected["mean"],*expected["interval95"]],
                                         rtol=0,atol=2e-12),f"Core source bootstrap not reproduced: {name}, {target}, {k}")
    selected,status,rule,criteria=decide(summaries)
    deltas={name:summarize(points[-1]-points[i],draws[:,-1]-draws[:,i]) for i,name in enumerate(core.ARMS)}
    fit_reports={name:file_entry(directory/"fit_report.json",output) for name,directory in dirs.items()}
    report=dict(schema="a4-fr-final-refinement-comparison-v1",selected_configuration=selected,status=status,
                decision_rule=rule,criteria=criteria,absolute=summaries,extension_minus_core=deltas,
                paired_unit="whole Omni development source groups",dev_images=len(ids),source_groups=len(cluster),samples=DRAWS,
                bootstrap_seed=core.SEEDS[0],training_seeds=list(core.SEEDS),selection_data="Omni train/dev only",
                primary_seed_and_three_seed_mean_both_required=True,summary_replay_tolerance=2e-12,
                core_receipt=file_entry(receipt_path,output),core_comparison=file_entry(paired_path,output),
                fit_reports=fit_reports,style_base=base,manifest_sha256=manifest,
                train_features_sha256=original["train_features_sha256"],dev_features_sha256=original["dev_features_sha256"],
                code_sha256=fit.digest(Path(__file__)))
    report_file=output/"paired_rank_dev.json"
    add_file(report_file,encoded(report))
    model=states[selected]
    head_file=dirs[selected]/"fr_r03_content_head.pt"
    coeff={"style_order":list(fit.STYLES),"tau":model["head"]["anchors"].tolist(),"alpha":model["head"]["alphas"].tolist()}
    contract=dict(original,status=status,selected_configuration=selected,style_checkpoint_path=core.relative(base_path/"best.pt",output),
                  head_path=core.relative(head_file,output),head_sha256=fit.digest(head_file),feature_set=model["feature_set"],
                  feature_names=model["feature_names"],coefficients=coeff,coefficients_sha256=hashlib.sha256(fit.canonical_bytes(coeff)).hexdigest(),
                  anchors_sha256=hashlib.sha256(np.asarray(coeff["tau"],dtype="<f4").tobytes()).hexdigest(),
                  alphas_sha256=hashlib.sha256(np.asarray(coeff["alpha"],dtype="<f4").tobytes()).hexdigest(),
                  final_selection=dict(report=file_entry(report_file,output),original_receipt=report["core_receipt"],rule=rule))
    add_file(output/"fr_content_freeze.json",encoded(contract))
    lines=["# FR 内容头最终开发集选择","",
           "同一冻结 FR 风格基座上，用 429 张开发图比较一次降质档内排序扩展与原四组。"
           "每个候选均使用三个预定种子。区间按 267 个来源组配对重采样 2,000 次。","",
           "| 候选 | 口径 | 降质 SRCC | 完整胜 crop80 | 联合正确胜错配 | 联合减纯风格 SRCC |",
           "|---|---|---:|---:|---:|---:|"]
    for name in names:
        for scope,label in zip(SCOPES,("固定主种子","三种子均值"),strict=True):
            data=summaries[name][scope]
            values=[f"{data[k]['mean']:.4f} [{data[k]['interval95'][0]:.4f}, {data[k]['interval95'][1]:.4f}]"
                    if data[k]["mean"] is not None and data[k]["interval95"] else "无定义" for k in KEYS]
            lines.append("| "+" | ".join([name,label,*values])+" |")
    lines+=["","扩展与原 F0 的差值使用相同抽样。联合正确胜错配的备选门槛另取原四个候选在对应口径下的最高胜率。","",
            "| 口径 | 降质 SRCC 增量 [95% 区间] | 原四组最高联合正确胜错配 | 正式条件全部满足 | 备选条件全部满足 |",
            "|---|---:|---:|---|---|"]
    for scope,label in zip(SCOPES,("固定主种子","三种子均值"),strict=True):
        gain=deltas["f0-archive"][scope]["degraded_srcc"]
        value=(f"{gain['mean']:.4f} [{gain['interval95'][0]:.4f}, {gain['interval95'][1]:.4f}]"
               if gain["mean"] is not None and gain["interval95"] else "无定义")
        crit=criteria[scope]
        lines.append(f"| {label} | {value} | {crit['best_core_joint_win']:.4f} | "
                     f"{'是' if all(crit['formal'].values()) else '否'} | {'是' if all(crit['alternative'].values()) else '否'} |")
    lines+=["","正式条件要求降质 SRCC ≥ 0.45、联合正确胜错配 ≥ 0.90、联合相对纯风格宏 SRCC ≥ −0.002。"
            "备选条件要求降质 SRCC 相对原 F0 提高至少 0.02、联合正确胜错配达到原四组最高值、"
            "联合相对纯风格宏 SRCC ≥ −0.002、内容完整胜 crop80 ≥ 0.90。"
            "主种子与三种子均值须同时满足同一组条件。仅达到备选条件的入选模型仍标记为实验性。",
            "",f"最终候选为 `{selected}`，开发集状态为 `{status}`。决策分支为 `{rule}`。",
            "","[所有配对差值区间与逐项门槛](paired_rank_dev.json) · [最终内容头回执](fr_content_freeze.json)",""]
    add_file(output/"rank_dev_report.md","\n".join(lines).encode())
    print(selected,status,rule,fit.digest(output/"fr_content_freeze.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase-root",type=Path,default=core.HERE)
    p.add_argument("--output",type=Path,help="Default: phase14/final, independent of the original fit directory")
    a=p.parse_args()
    phase=a.phase_root.resolve(strict=True)
    out=(a.output or phase/"phase14/final").resolve()
    core.require(out not in [(phase/p).resolve() for p in ("phase14/fit","phase14/rank-refinement/within-degraded")],
                 "Final outputs require a separate directory")
    run(phase,out)
