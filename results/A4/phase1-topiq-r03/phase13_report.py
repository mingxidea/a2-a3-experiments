"""Recompute Omni development metrics and paired source-group intervals for Phase 1.3."""
import argparse
from collections import defaultdict
import csv
import importlib
import json
from pathlib import Path
import re
import statistics
import sys
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

import run_phase13 as plan


PAIR_SHA = "cab3686bf13830ea58a5356ff5d1a8471b1b1e0febd2d7d37faf44723ccc213e"
PARENT = "phase12"
SEED = 20261120
NAME = re.compile(r"^(nr|fr)-(256|384)-(main10|aux22)-(fresh-narrow|narrow|wide|query)(?:-(invvar|noise))?-s(2026112[012])$")
TIERS = ("matched","mismatched","degraded")
comp = None


def comparison_api(repo):
    legacy = repo / "style-topiq-r01-training"
    if not (legacy/"topiq_evaluate.py").is_file():
        raise ValueError("Pass --repo with the legacy project source checkout")
    sys.path.insert(0,str(legacy))
    return importlib.import_module("compare_runs")


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp,strict=True))


def write_csv(path, rows):
    staged = path.with_suffix(".csv.part")
    with staged.open("w", encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(path)


def roster(manifest):
    if plan.digest(manifest) != plan.MANIFEST:
        raise ValueError("Unexpected A4 manifest")
    m = json.loads(manifest.read_bytes())
    dev = sorted(m["splits"]["dev"], key=lambda row:row["id"])
    compact = [(r["id"],r["group"],r["scores"]) for r in dev]
    if set(m["splits"]) != {"train","dev"} or comp.object_sha(compact) != comp.DEV_SHA:
        raise ValueError("Development identity differs")
    return [r["id"] for r in dev], [r["group"] for r in dev], np.array([r["scores"] for r in dev])


def replay_checkpoint(directory,report,arm):
    best = None
    for row in json.loads((directory/"dev_trace.json").read_bytes()):
        for weights in ("raw","ema"):
            m = row[weights]["dev"]["macro"]
            score = row[weights]["score"]
            if any(m[k] is None for k in ("srcc","plcc","rmse")):
                if score is not None:
                    raise ValueError("Undefined epoch correlation produced a selection score")
                continue
            computed = .5*(m["srcc"]+m["plcc"]-m["rmse"])
            if score is None or not np.isfinite(score) or abs(score-computed)>1e-9:
                raise ValueError(f"Raw/EMA epoch criterion differs in {directory}")
            if best is None or score>best[0]:
                best=(score,row["epoch"],weights)
    selected=report["selection"]
    if best is None or best != (selected["score"],selected["epoch"],selected["weights"]):
        raise ValueError(f"Selected checkpoint is not the winning raw/EMA epoch: {directory}")
    smoke=report["gradient_smoke"]
    if (smoke["changed_buffers"] or smoke["changed_frozen_parameters"] or not smoke["checked_optimizer_decay"]
            or len(smoke["train_ids"])!=32 or len(set(smoke["train_ids"]))!=32):
        raise ValueError(f"First-step raw evidence differs: {directory}")
    if report["mode"]=="fr":
        convs=smoke["weight_pool_convs"]
        if len(convs)!=15 or not all(c["gradient_backed_update"] for c in convs.values()):
            raise ValueError(f"FR gate convolution gradient evidence differs: {directory}")
    if arm is not None:
        shapes=smoke["backbone_input_shapes"]
        changes=smoke["output_row_gradient_backed_updates"]
        if (not shapes or shapes[0]!=[32,3,arm.size,arm.size] or not changes
                or any(len(rows)!=(22 if arm.aux else 10) or not all(rows) for rows in changes.values())):
            raise ValueError(f"Image tensor geometry or main/aux gradient evidence differs: {directory}")


def tier_replay(directory, report, ids, groups, preds, archive):
    arr = np.full((len(ids),3,10),np.nan)
    names = {identity:i for i,identity in enumerate(ids)}
    expected_cols = ("matched_ref_sha256","mismatched_ref_sha256","degraded_ref_png_sha256")
    content = np.array([[float(archive[i][s+"_c"]) for s in TIERS] for i in ids])
    for item in table(directory / "dev_reference_tiers.csv"):
        i = names[item["image_id"]]
        t = TIERS.index(item["tier"])
        expected = archive[ids[i]]
        if (np.isfinite(arr[i,t]).any() or item["group"] != groups[i] or expected["group"] != groups[i]
                or item["reference_sha256"] != expected[expected_cols[t]]
                or abs(float(item["archived_content"])-content[i,t]) > 1e-7):
            raise ValueError(f"Duplicate or inconsistent archived reference at {ids[i]} {TIERS[t]}")
        arr[i,t] = [float(item["prediction_"+s]) for s in plan.STYLES]
    if not np.isfinite(arr).all() or not np.allclose(arr[:,0],preds,atol=2e-5,rtol=0):
        raise ValueError("Archived tier scores missing or matched scores do not replay the selected predictions")
    tier = report["dev_reference_tiers"]
    wins = (arr[:,:1,:] > arr[:,1:,:]).mean(axis=2)
    for t,s in enumerate(TIERS[1:]):
        recorded = tier["matched_minus_"+s]
        delta = arr[:,0]-arr[:,t+1]
        if (abs(wins[:,t].mean()-recorded["matched_preference_win_rate"]) > 1e-10
                or abs(delta.mean()-recorded["mean_matched_minus_changed"]) > 1e-7):
            raise ValueError("Reference sensitivity does not replay")
        for j,style in enumerate(plan.STYLES):
            rs = recorded["per_style"][style]
            if (abs((delta[:,j]>0).mean()-rs["win_rate"]) > 1e-10 or abs(delta[:,j].mean()-rs["mean_delta"]) > 1e-7
                    or int((delta[:,j]==0).sum()) != rs["ties"]):
                raise ValueError("Per-profile sensitivity does not replay")
    for j,s in enumerate(TIERS):
        actual = spearmanr(arr[:,j].mean(axis=1),content[:,j].astype(np.float32)).statistic
        if abs(actual-tier["mean_style_prediction_vs_archived_content_srcc"][s]) > 5e-5:
            raise ValueError("Archived content correlation differs")
    return wins


class ReadOnlyPlan(plan.Schedule):
    def train(self, mode, arm, seed):
        return self.loaded[mode,arm.name(),seed]["report"]

    def status(self, state, candidate=None):
        pass


def intervals(labels,groups,families,mode,n):
    """Use identical 267 source resamples for all heads, seeds, baseline and factor effects."""
    ordered = [(name,i) for name,rs in families.items() for i in plan.SEEDS if i in rs]
    candidates = [families[k][i]["run"].predictions for k,i in ordered]
    draws,n_groups = comp.resample(labels,labels,candidates,groups,samples=n,seed=SEED)
    if n_groups != 267:
        raise ValueError("Expected exactly 267 source groups")
    means,estimates,tier_draws,tier_points={},{},{},{}
    if mode=="fr":
        samples = defaultdict(list)
        for i,group in enumerate(groups):
            samples[group].append(i)
        groups_i = [samples[g] for g in sorted(samples)]
        rng = np.random.default_rng(SEED)
        W = np.zeros((n,len(labels)))
        for b in range(n):
            chosen = rng.integers(n_groups,size=n_groups)
            selected = np.concatenate([groups_i[i] for i in chosen])
            W[b] = np.bincount(selected,minlength=len(labels))/len(selected)
    pos = {k:i for i,k in enumerate(ordered)}
    for name,rs in families.items():
        if set(rs)!=set(plan.SEEDS):
            continue
        means[name] = np.mean([draws[pos[name,s]] for s in plan.SEEDS],axis=0)
        estimates[name] = np.mean([comp.metric_array(rs[s]["run"].absolute) for s in plan.SEEDS],axis=0)
        if mode=="fr":
            wins = np.mean([rs[s]["wins"] for s in plan.SEEDS],axis=0)
            tier_points[name],tier_draws[name] = wins.mean(axis=0), W @ wins
    def contrast(terms):
        d = sum(c*means[k] for k,c in terms.items())
        pts = sum(c*estimates[k] for k,c in terms.items())
        result=comp.summarize(d,comp.metric_dict(pts),.95)
        if mode=="fr":
            dw = sum(c*tier_draws[k] for k,c in terms.items())
            est = sum(c*tier_points[k] for k,c in terms.items())
            result["matched_preference_win_rate"]={t:dict(point_estimate=float(est[i]),
                    interval=np.quantile(dw[:,i],[.025,.975]).tolist()) for i,t in enumerate(TIERS[1:])}
        return dict(coefficients=terms,**result)
    C,A,B,AB = (a.name() for a in plan.FACTORS)
    jobs = {f"{k}_minus_phase12":{k:1,PARENT:-1} for k in means if k != PARENT}
    for name in means:
        if name not in (PARENT,C) and C in means:
            jobs[name+"_minus_256_main10"]={name:1,C:-1}
    if all(k in means for k in (C,A,B,AB)):
        jobs.update(resolution_at_10={B:1,C:-1},resolution_at_22={AB:1,A:-1},
                    auxiliary_at_256={A:1,C:-1},auxiliary_at_384={AB:1,B:-1},
                    resolution_auxiliary_interaction={AB:1,B:-1,A:-1,C:1})
    for k in means:
        if k.endswith(("-invvar","-noise")):
            control=k.rsplit("-",1)[0]
            if control in means:
                jobs[k+"_minus_matched_control"]={k:1,control:-1}
        elif k.endswith(("-wide","-query")):
            for head in ("narrow","fresh-narrow"):
                control = k.rsplit("-",1)[0]+"-"+head
                if control in means:
                    jobs[k+"_minus_"+head]={k:1,control:-1}
    return {k:contrast(v) for k,v in jobs.items()}


def compare_legacy(args,mode,selected,paths):
    """Run the archived comparator, supplying the already verified dev-only labels."""
    module_name="_phase13_selected_legacy_comparator"
    spec=importlib.util.spec_from_file_location(module_name,comp.__file__)
    comparator=importlib.util.module_from_spec(spec)
    sys.modules[module_name]=comparator
    try:
        spec.loader.exec_module(comparator)
    finally:
        sys.modules.pop(module_name,None)
    def dev_only(manifest, unused):
        ids,groups,labels=roster(manifest)
        return ids,groups,labels,plan.MANIFEST
    comparator.read_labels=dev_only
    prefix="nr-post-attention" if mode=="nr" else "fr-transfer-nr-post-attention"
    legacy=args.legacy_runs or (args.repo or args.archive.resolve().parents[2])/"results-r01"
    names=(("frozen-v1",legacy/(mode+"-v1")),("R01-b4",legacy/prefix),("R01-b8",legacy/(prefix+"-b8-e24")))
    options=SimpleNamespace(manifest=args.manifest,ratings=None,mode=mode,baseline=names,
                            candidate=[("selected",p) for p in paths],bootstrap_samples=args.bootstrap,seed=SEED)
    result=comparator.evaluate(options)
    record=result["candidates"]["selected"]
    recorded=sorted(record["seeds"],key=lambda r:r["training_seed"])
    if [r["training_seed"] for r in recorded]!=list(plan.SEEDS) or set(result["baselines"])!={k for k,p in names}:
        raise ValueError("Legacy comparison omitted a required seed or baseline")
    result.update(selected_configuration=selected,deployment_seed=plan.SEEDS[0],
                  deployment_checkpoint_sha256=recorded[0]["checkpoint_sha256"],
                  comparator_sha256=plan.digest(Path(comp.__file__)),
                  label_adapter="pinned A4 development rows; historical four-split table was not reopened")
    return result


def gate_rows(mode,families):
    means={name:plan.mean_metrics([rs[s]["report"] for s in plan.SEEDS])
           for name,rs in families.items() if set(rs)==set(plan.SEEDS)}
    output=[]
    for name,m in means.items():
        if name==PARENT:
            continue
        size,supervision=name.split("-",2)[:2]
        donors=[PARENT]
        if name.endswith(("-invvar","-noise")):
            donors += [name.rsplit("-",1)[0]]
        elif name.endswith(("-wide","-query")):
            prefix=size+"-"+supervision+"-"
            donors += [prefix+"narrow",prefix+"fresh-narrow"]
        elif not name.endswith("-fresh-narrow"):
            donors += [plan.Arm().name()]
        for ref in dict.fromkeys(donors):
            if ref not in means or ref==name:
                continue
            b=means[ref]
            delta={k:m[k]-b[k] for k in b}
            failures=[]
            if m["joint"]<=b["joint"]:
                failures.append("联合分未增加")
            if m["srcc"]<=b["srcc"] and m["weak_mean"]<=b["weak_mean"]:
                failures.append("宏 SRCC 和 Ghibli/Origami 平均 SRCC 均未增加")
            if m["srcc"]<b["srcc"]-.002:
                failures.append("宏 SRCC 降幅超过 0.002")
            if m["rmse"]>b["rmse"]+.002:
                failures.append("RMSE 升幅超过 0.002")
            for k in plan.WEAK:
                if m[k]<b[k]-.005:
                    failures.append(k+" SRCC 降幅超过 0.005")
            for k,label in (("mismatched","正确对错配"),("degraded","正确对降质")):
                if mode=="fr" and m[k]<b[k]-.01:
                    failures.append(label+"胜率降幅超过 1 个百分点")
            eligible=plan.improves(mode,m,b)
            if eligible!= (not failures):
                raise ValueError("Diagnostic criteria differ from the fixed scheduler")
            output.append(dict(mode=mode,configuration=name,control=ref,passed=eligible,
                failed_checks=" / ".join(failures),**{k+"_delta":delta.get(k) for k in
                ("joint","srcc","plcc","rmse","Ghibli","Origami","3D_Chibi","weak_mean","mismatched","degraded")}))
    return output


def main(args):
    global comp
    comp=comparison_api(args.repo.resolve() if args.repo else args.archive.resolve().parents[2])
    ids,groups,labels=roster(args.manifest)
    archive_path=args.archive
    if plan.digest(archive_path)!=PAIR_SHA:
        raise ValueError("Development reference archive SHA-256 mismatch")
    archive={row["id"]:row for row in table(archive_path)}
    if set(archive)!=set(ids):
        raise ValueError("Development reference IDs differ from the labels")
    runs,first_batch={},{}
    modes=("nr","fr") if args.mode=="both" else (args.mode,)
    def add(mode,name,seed,arm,directory):
        report=plan.check_report(directory,mode,seed,arm)
        replay_checkpoint(directory,report,arm)
        batch=report["gradient_smoke"]["train_ids"]
        if first_batch.setdefault(seed,batch)!=batch:
            raise ValueError(f"Matched seed starts with a different physical batch: {directory}")
        rr=comp.load_run(directory,mode,ids,labels,plan.MANIFEST)
        wins=tier_replay(directory,report,ids,groups,rr.predictions,archive) if mode=="fr" else None
        runs[mode,name,seed]=dict(report=report,run=rr,wins=wins,path=directory)
    for mode in modes:
        for seed in plan.SEEDS:
            add(mode,PARENT,seed,None,plan.parent_run(args.parents,mode,seed))
    for path in sorted(args.runs.glob("*/dev_report.json")):
        match=NAME.fullmatch(path.parent.name)
        if match is None or match[1] not in modes:
            continue
        mode,size,aux,head,weight,seed=match.groups()
        report=json.loads(path.read_bytes())
        if args.partial:
            expected=["best.pt","protocol.json","gradient_smoke.json","dev_trace.json","dev_predictions.csv"]
            if mode=="fr":
                expected.append("dev_reference_tiers.csv")
                if report["dev_reference_tiers"]["status"]!="complete":
                    continue
            if not all((path.parent/n).is_file() for n in expected):
                continue  # a still-transferring checkpoint is reconsidered on the next pass
        arm=plan.Arm(int(size),aux=="aux22",head,weight or "uniform")
        add(mode,arm.name(),int(seed),arm,path.parent)
    winner={}
    if not args.partial:
        checked=ReadOnlyPlan(SimpleNamespace(mode=args.mode,output=args.runs,manifest=args.manifest,
                                             parents=args.parents,stage="full"))
        checked.loaded=runs
        checked.run()
        winner=checked.decisions
    data,rows,per_seed,representatives,tier_profiles,legacy_results,checks={},{},[],{},[],{},[]
    for mode in modes:
        families=defaultdict(dict)
        for (m,k,s),entry in runs.items():
            if m==mode:
                families[k][s]=entry
        data[mode]=intervals(labels,groups,families,mode,args.bootstrap)
        checks.extend(gate_rows(mode,families))
        for name,seeds in families.items():
            individual=[]
            for seed,entry in seeds.items():
                m=plan.values(entry["report"])
                m.update({style+"_"+k:v for style,col in entry["run"].absolute["per_style"].items() for k,v in col.items()})
                tiercols = {}
                if mode=="fr":
                    tier=entry["report"]["dev_reference_tiers"]
                    tiercols.update({"matched_minus_"+name:tier["matched_minus_"+name]["mean_matched_minus_changed"]
                                     for name in TIERS[1:]})
                    tiercols.update({s+"_content_srcc":tier["mean_style_prediction_vs_archived_content_srcc"][s] for s in TIERS})
                else:
                    m.update({k:None for k in ("mismatched","degraded")})
                    tiercols=dict.fromkeys(["matched_minus_"+s for s in TIERS[1:]] + [s+"_content_srcc" for s in TIERS])
                m.update(tiercols)
                r=entry["report"]
                per_seed.append(dict(mode=mode,configuration=name,seed=seed,epoch=r["selection"]["epoch"],
                              weights=r["selection"]["weights"],checkpoint_sha256=r["checkpoint_sha256"],
                              init_checkpoint_sha256=r["protocol"]["init_checkpoint_sha256"],
                              predictions_sha256=r["dev_predictions_sha256"],
                              tier_predictions_sha256=r["dev_reference_tiers"].get("csv_sha256"),
                              dev_report_sha256=entry["run"].info["report_sha256"],**m))
                individual.append(m)
            out=dict(mode=mode,configuration=name,n=len(seeds),seed_set="|".join(map(str,sorted(seeds))),
                     status="three_seed" if len(seeds)==3 else "incomplete")
            for metric in sorted(individual[0]):
                vals=[r[metric] for r in individual if r[metric] is not None]
                out[metric+"_mean"]=statistics.mean(vals) if vals else None
                out[metric+"_sample_sd"]=statistics.stdev(vals) if len(vals)>1 else None
            rows[mode,name]=out
            if mode=="fr":
                for style in plan.STYLES:
                    for tier in TIERS[1:]:
                        measurements=[r["report"]["dev_reference_tiers"]["matched_minus_"+tier]["per_style"][style]
                                      for r in seeds.values()]
                        vals={k:[item[k] for item in measurements] for k in ("win_rate","mean_delta","ties")}
                        row=dict(configuration=name,n_seeds=len(seeds),style=style,comparison="matched_minus_"+tier)
                        for k,vs in vals.items():
                            row[k+"_mean"]=statistics.mean(vs)
                            row[k+"_sample_sd"]=statistics.stdev(vs) if len(vs)>1 else None
                        tier_profiles.append(row)
        if mode in winner:
            k=winner[mode]["selected"]
            seeds=families[k]
            ordered=sorted(seeds,key=lambda s:(seeds[s]["report"]["selection"]["score"],s))
            middle=ordered[1]
            common=args.parents if k==PARENT else args.runs
            deploy=plan.SEEDS[0]
            representatives[mode]=dict(configuration=k,gate=winner[mode]["target_met"],seed=deploy,
                deployment_seed=deploy,deployment_checkpoint_sha256=seeds[deploy]["report"]["checkpoint_sha256"],
                deployment_path=str((seeds[deploy]["path"]/"best.pt").relative_to(common)),
                representative_rule="deployment seed 20261120 fixed before 384px or auxiliary three-seed results; shared with content head",
                median_joint_seed_descriptive_only=middle,
                root="phase12_parents" if k==PARENT else "phase13_runs",
                checkpoints=[dict(seed=s,relative=str((seeds[s]["path"]/"best.pt").relative_to(common)),
                                 sha256=seeds[s]["report"]["checkpoint_sha256"]) for s in plan.SEEDS])
            legacy_results[mode]=compare_legacy(args,mode,k,[seeds[s]["path"] for s in plan.SEEDS])
    args.output.mkdir(parents=True,exist_ok=True)
    suffix="_partial" if args.partial else ""
    def dest(name,ext):
        return args.output/(name+suffix+"."+ext)
    write_csv(dest("phase1_style_ablation_table","csv"),list(rows.values()))
    # Columns are equal across NR/FR and order is fixed by the first row.
    write_csv(dest("phase13_per_seed","csv"),per_seed)
    if tier_profiles:
        write_csv(dest("phase13_fr_by_style","csv"),tier_profiles)
    if checks:
        write_csv(dest("phase13_gate_evidence","csv"),checks)
    legacy_sha={}
    for mode,result in legacy_results.items():
        target=dest("paired_selected_legacy_"+mode,"json")
        plan.save_json(target,result)
        legacy_sha[mode]=plan.digest(target)
    plan.save_json(dest("phase13_paired_intervals","json"),dict(split="dev",images=429,groups=267,
        samples=args.bootstrap,seed=SEED,confidence=.95,unit="whole source group, paired across arms and seeds",
        seed_statistic="mean metric across three seeds; CIs condition on these seeds",comparisons=data))
    plan.save_json(dest("phase13_selection","json"),dict(partial=args.partial,manifest_sha256=plan.MANIFEST,
        deployment_seed=plan.SEEDS[0],deployment_seed_alignment="fixed before 384px/auxiliary three-seed results",
        decisions=winner,representatives=representatives,
        first_train_batch_by_seed_sha256={s:comp.object_sha(batch) for s,batch in first_batch.items()},
        report_source_sha256=plan.digest(Path(__file__)),schedule_source_sha256=plan.digest(Path(plan.__file__)),
        paired_selected_legacy_sha256=legacy_sha,
        source_dev_pairs_sha256=PAIR_SHA,
        csv_sha256=plan.digest(dest("phase1_style_ablation_table","csv")),
        seeds_csv_sha256=plan.digest(dest("phase13_per_seed","csv")),
        gate_evidence_sha256=plan.digest(dest("phase13_gate_evidence","csv")) if checks else None,
        fr_by_style_sha256=plan.digest(dest("phase13_fr_by_style","csv")) if tier_profiles else None,
        intervals_sha256=plan.digest(dest("phase13_paired_intervals","json"))))
    notes=["# Phase 1.3 风格偏好消融","", f"开发集共 429 张图、267 个来源组。已核验 {len(runs)-3*len(modes)} 次 Phase 1.3 训练。"
           +f"各行给出已完成种子的均值，样本标准差与全部画像的三项指标见[逐项表](phase1_style_ablation_table{suffix}.csv)。","",
           "|模型|配置|种子数|宏 SRCC|宏 PLCC|宏 RMSE|Ghibli|Origami|3D Chibi|正确对错配|正确对降质|",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (mode,name),r in rows.items():
        cols=["—" if r[k+"_mean"] is None else f"{r[k+'_mean']:.4f}"
              for k in ("srcc","plcc","rmse","Ghibli","Origami","3D_Chibi","mismatched","degraded")]
        notes.append("|"+"|".join([mode.upper(),name,str(r["n"]),*cols])+"|")
    for mode,w in winner.items():
        r=representatives[mode]
        notes+=["",f"{mode.upper()} 依预先规定的规则选择 {w['selected']}，部署使用固定种子 {r['deployment_seed']}。"
               +f"开发联合分居中的种子为 {r['median_joint_seed_descriptive_only']}，用于描述三种子敏感性。"
               +("该配置达到本阶段预设开发集门槛。" if w["target_met"] else "该配置仍有开发集门槛未达到。")]
        highest=max((v for (m,k),v in rows.items() if m==mode and v["n"]==3),key=lambda v:v["srcc_mean"])
        chosen=rows[mode,w["selected"]]
        notes.append(f"实测宏 SRCC 最高的配置为 {highest['configuration']}（{highest['srcc_mean']:.5f}），"
                     f"部署配置的宏 SRCC 为 {chosen['srcc_mean']:.5f}。")
    control=plan.Arm().name()
    wide=plan.Arm(head="wide").name()
    fresh=plan.Arm(head="fresh-narrow").name()
    if all(("fr",k) in rows and rows["fr",k]["n"]==3 for k in (wide,fresh,control)):
        cw,cr,cc=[rows["fr",k] for k in (wide,fresh,control)]
        diff=data["fr"][wide+"_minus_fresh-narrow"]["matched_preference_win_rate"]["mismatched"]
        lo,hi=diff["interval"]
        d=100*diff["point_estimate"]
        notes+=["","## FR 宽头的两个对照","",
            f"与继承 1.2 评分头的窄头相比，C1 宽头的宏 SRCC 从 {cc['srcc_mean']:.5f} 提高到 {cw['srcc_mean']:.5f}，"
            f"匹配胜过错配从 {100*cc['mismatched_mean']:.2f}% 提高到 {100*cw['mismatched_mean']:.2f}%，"
            f"匹配胜过降质从 {100*cc['degraded_mean']:.2f}% 提高到 {100*cw['degraded_mean']:.2f}%。","",
            f"控制重新初始化评分头的影响时，对照窄头的正确对错配胜率为 {100*cr['mismatched_mean']:.4f}%，"
            f"宽头为 {100*cw['mismatched_mean']:.4f}%，差 {d:+.4f} 个百分点，配对 95% 区间为 "
            f"[{100*lo:+.2f}, {100*hi:+.2f}] 个百分点。该对照的宏 SRCC 差为 "
            f"{cw['srcc_mean']-cr['srcc_mean']:+.5f}，正确对降质胜率差为 "
            f"{100*(cw['degraded_mean']-cr['degraded_mean']):+.4f} 个百分点。"]
        failure=next(v for v in checks if v["mode"]=="fr" and v["configuration"]==wide and v["control"]==fresh)
        if failure["failed_checks"]=="正确对错配胜率降幅超过 1 个百分点":
            notes.append(f"按事先规定的三种子均值，每一项参考胜率最多允许下降 1.0000 个百分点。"
                         f"宽头在该错配对照上多降 {abs(d)-1:.4f} 个百分点，这是它在 C 阶段被淘汰的唯一指标。")
    if checks:
        notes+=["",f"各配置相对同预算对照及上一阶段起点的逐项增减和具体淘汰原因见[遴选明细](phase13_gate_evidence{suffix}.csv)。"]
    if args.partial:
        notes+=["","训练尚在进行，阶段选模须等规定配置和三种子全部核验。部署种子已预定为 20261120，与 FR 内容头一致。"]
    if legacy_results:
        notes+=["","## 与冻结 v1 和 R01 的同图比较","",
            "表中前三项为入选配置三种子的平均指标减去历史模型的对应指标，括号为 267 个来源组的配对 95% 区间。最后一列单列部署种子。RMSE 的负值表示误差减小。","",
            "|模式|历史模型|宏 SRCC 差|宏 PLCC 差|宏 RMSE 差|20261120 宏 SRCC 差|",
            "|---|---|---:|---:|---:|---:|"]
        for mode,result in legacy_results.items():
            selected=result["candidates"]["selected"]
            deploy=next(r for r in selected["seeds"] if r["training_seed"]==plan.SEEDS[0])
            for baseline in ("frozen-v1","R01-b4","R01-b8"):
                summary=selected["paired_differences_of_seed_mean"][baseline]["macro"]
                pieces=[]
                for metric in ("srcc","plcc","rmse"):
                    v=summary[metric]
                    lo,hi=v["interval"]
                    pieces.append(f"{v['point_estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                v=deploy["paired_differences"][baseline]["macro"]["srcc"]["point_estimate"]
                notes.append("|"+"|".join([mode.upper(),baseline,*pieces,f"{v:+.4f}"])+"|")
        notes+=[""," · ".join(f"[{m.upper()} 逐种子与逐画像配对结果](paired_selected_legacy_{m}.json)"
                              for m in legacy_results)]
    notes+=["",f"双因素的逐项效应、交互项以及同源配对 95% 区间见[配对结果](phase13_paired_intervals{suffix}.json)。置信区间以相同图像来源作重采样，条件于这三个训练种子。"
            ,"","十画像目标来自校准后的 VLM 评分。参考胜率按同一目标图和画像严格大于另一参考计数，平分留在分母。"]
    dest("phase13_report","md").write_text("\n".join(notes)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","runs","parents","archive","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--repo",type=Path,help="source checkout if the archived dev_pairs.csv was staged separately")
    p.add_argument("--legacy-runs",type=Path,help="directory containing the frozen v1 and two R01 dev runs for each mode")
    p.add_argument("--mode", choices=("both","fr","nr"),default="both")
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--partial",action="store_true",help="write provisional *_partial files without choosing a winner")
    options=p.parse_args()
    if options.bootstrap<2:
        p.error("at least two bootstrap replicates required")
    main(options)
