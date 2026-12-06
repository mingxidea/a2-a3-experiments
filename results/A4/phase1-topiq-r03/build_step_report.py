"""Generate Phase 1.1/1.2 development tables, report and verification evidence.

--runs accepts an individual run or a directory containing runs, repeated as needed.
--paired accepts compare_runs.py JSON files or a directory containing paired_*.json.
Missing paired intervals are computed from actual predictions unless --no-compute-ci.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SEEDS = {20261120, 20261121, 20261122}
M = ("srcc", "plcc", "rmse")
WEAK = ("Ghibli", "Origami", "3D_Chibi")
DATA_SHA = "a055b77732363a302dd59942ffc46dc33814d4228dc80cf56487f1e60e9f4403"
LABEL_SHA = "7667c4139e1d4ba382f65bb36399b649a04866e82101de5be66e0a21554dea31"
MAIN_SHA = "117994ac5075d670584f3b9f91bf47d5736050f49494525ed536313e7d459a0c"
DEV_PAIRS = REPO/"fr-r02/archive/dev_pairs.csv"
DEV_PAIRS_SHA = "cab3686bf13830ea58a5356ff5d1a8471b1b1e0febd2d7d37faf44723ccc213e"
TIER_FIELDS = {"matched":"matched_ref_sha256", "mismatched":"mismatched_ref_sha256",
               "degraded":"degraded_ref_png_sha256"}
OLD = {"nr": {"R01-b4": "nr-post-attention", "R01-b8": "nr-post-attention-b8-e24", "frozen-v1": "nr-v1"},
       "fr": {"R01-b4": "fr-transfer-nr-post-attention", "R01-b8": "fr-transfer-nr-post-attention-b8-e24",
              "frozen-v1": "fr-v1"}}
FILES = ("protocol.json", "dev_report.json", "dev_trace.json", "gradient_smoke.json")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def relative(path, output):
    return Path(os.path.relpath(path.resolve(), output.resolve())).as_posix()


def link(name, path, output):
    return f"[{name}](<{relative(path, output)}>)"


def check(test, detail):
    if not test:
        raise ValueError(detail)


def fixed(x, digits=4):
    return "待核" if x is None else f"{x:.{digits}f}"


def pct(x):
    return "待核" if x is None else f"{x*100:.2f}%"


def avg(values):
    return statistics.mean(values) if all(x is not None for x in values) else None


def summary_metrics(data):
    styles = data.get("per_style", data.get("styles"))
    return {**{m: float(data["macro"][m]) for m in M},
            **{s: float(styles[s]["srcc"]) for s in WEAK}}


def key_for(protocol):
    # Match the seed-independent comparison used by compare_runs.py.
    kept = {k:v for k,v in protocol.items() if k not in ("seed", "device_name", "threads", "init_checkpoint_sha256")}
    kept["uses_previous_stage_checkpoint"] = protocol.get("init_checkpoint_sha256") is not None
    return hashlib.sha256(json.dumps(["R03", kept], ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def inspect_smoke(sm, protocol, train_ids):
    groups = sm["groups"]
    good = bool(groups) and all(g["tensors_with_gradient_backed_update"] > 0 and g["raw_gradient_nonzero"] > 0
                                and g["parameter_delta_abs_max"] > 0 for g in groups.values())
    frozen = (sm["frozen_bn_modules"] == len(set(sm["frozen_bn_names"])) == 53 and
              sm["checked_bn_affine_tensors"] == 106 and sm["checked_bn_buffers"] == 159 and
              sm["frozen_decoder_self_attention"] > 0 and sm["frozen_parameter_tensors"] > 0 and
              all(sm[k] == [] for k in ("changed_buffers","changed_frozen_parameters","frozen_parameters_with_grad")))
    ids = set(sm["train_ids"])
    real = (sm["device"].startswith("cuda") and sm["train_images_decoded_online"] and ids <= train_ids and
            sm["real_batch_size"] == len(sm["train_ids"]) == len(ids) == protocol["batch_size"] and
            sm["input_main10_sha256"] == MAIN_SHA and sm["mode"] == protocol["mode"] and sm["variant"] == protocol["variant"])
    conv = sm["weight_pool_convs"]
    gates = sum(g["gradient_backed_update"] and g["parameter_changed"] and g["raw_gradient_nonzero"]>0
                for g in conv.values())
    bridge = protocol["variant"] != "post-attention"
    if bridge:
        good = good and {"weight_pool", "sa_attn_blks", "dim_reduce"} <= groups.keys()
        if protocol["mode"] == "fr":
            expected = {f"weight_pool.{i}.{j}.weight" for i in range(5) for j in (0,2,4)}
            good = good and conv.keys() == expected and gates == 15
        if protocol["variant"] == "mid-bridge-layer4":
            good = good and "layer4" in groups
    return {"passed": bool(real and frozen and good and sm["checked_optimizer_decay"] and sm["passed"] and not sm["violations"]),
            "real": bool(real), "frozen": bool(frozen), "groups": len(groups), "gates": gates,
            "bn": sm["frozen_bn_modules"], "unused": sm["frozen_decoder_self_attention"], "batch":len(ids)}


def ref_counts(path, expected_sha, dev, styles, mode, groups):
    if not path.is_file():
        return None
    check(sha(path) == expected_sha, f"Prediction SHA mismatch at {path}")
    seen, permutation, counts, references = set(), set(), [0]*len(groups), {}
    compared = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = r["image_id"]
            check(k in dev and k not in seen and r["training_split"]=="dev" and r["mode"]==mode, f"Prediction IDs at {path}")
            seen.add(k)
            if mode == "fr":
                other = r["mismatch_reference_id"]
                check(other in dev and other not in permutation and dev[k] != dev[other], f"Wrong-reference ID at {path}")
                permutation.add(other)
                references[k]=other
                for s in styles:
                    a,b = float(r["prediction_"+s]),float(r["reference_mismatch_"+s])
                    check(0<=a<=1 and 0<=b<=1, f"Invalid score at {path}")
                    counts[groups[dev[k]]] += a>b
                    compared += 1
    check(seen==dev.keys(), f"Incomplete development grid {path}")
    map_sha=hashlib.sha256(json.dumps(references,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return (counts,compared,map_sha) if mode=="fr" else None


def checked_tiers(root, meta, dev, styles, archive):
    t = meta.get("dev_reference_tiers", {})
    if meta["mode"] == "nr":
        return "不适用", None
    path = root/"dev_reference_tiers.csv"
    if t.get("status") != "complete" or not path.is_file():
        return "待核", None
    check(sha(path) == t["csv_sha256"] and t["n"] == len(dev), f"Tier integrity at {path}")
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            k,tier = row["image_id"],row["tier"]
            check(k in dev and row["group"]==dev[k] and tier in TIER_FIELDS and
                  (k,tier) not in table, f"Invalid tier grid at {path}")
            check(row["reference_sha256"]==archive[k][TIER_FIELDS[tier]] and
                  abs(float(row["archived_content"])-float(archive[k][tier+"_c"])) < 1e-6,
                  f"Reference pixels or archived content changed at {path}, {k}, {tier}")
            values=[float(row["prediction_"+s]) for s in styles]
            check(all(0<=x<=1 for x in values),f"Invalid prediction at {path}, {k}, {tier}")
            table[k,tier] = values
    check(len(table)==3*len(dev), f"Incomplete tier grid at {path}")
    for tier, field in (("mismatched","matched_minus_mismatched"),("degraded","matched_minus_degraded")):
        value = sum(a>b for k in dev for a,b in zip(table[k,"matched"],table[k,tier],strict=True))/(len(dev)*len(styles))
        check(abs(value-t[field]["matched_preference_win_rate"])<1e-6, f"Tier win rate at {path}")
    return "已核", value


def load_runs(roots, dev, styles, train, groups, archive, log):
    locations = set()
    for root in roots:
        if not root.is_dir():
            log.append(f"PENDING run directory {root}")
            continue
        if any((root/n).exists() for n in FILES):
            locations.add(root.resolve())
        else:
            locations.update(p.parent.resolve() for p in root.rglob("protocol.json"))
            locations.update(p.parent.resolve() for p in root.glob("*/launch.log"))
    runs, pending, by_digest = [], [], {}
    for root in sorted(locations):
        cfg_path = root/FILES[0]
        if not cfg_path.is_file():
            pending.append((root,"缺协议"))
            continue
        pro = read(cfg_path)
        if pro.get("schema") != 1 or pro.get("variant") not in ("post-attention","mid-bridge","mid-bridge-layer4") or "ablation" in pro:
            continue
        if pro["variant"]=="post-attention" and pro.get("epochs")==98:
            continue
        missing = [n for n in FILES if not (root/n).is_file()]
        if missing:
            pending.append((root,", ".join(missing)))
            continue
        meta,trace,sm = [read(root/n) for n in FILES[1:]]
        check(meta["protocol"] == pro and meta["gradient_smoke"] == sm and
              (meta["mode"],meta["variant"],meta["seed"])==(pro["mode"],pro["variant"],pro["seed"]),
              f"Training identity differs between artifacts at {root}")
        check(pro["input_sha256"]==DATA_SHA and pro["main10_sha256"]==MAIN_SHA and pro["styles"]==styles,
              f"Training split/labels do not match at {root}")
        sel, numbers = meta["selection"], summary_metrics(meta["dev"])
        check([v["epoch"] for v in trace] == list(range(1,len(trace)+1)) and 1<=sel["epoch"]<=len(trace),
              f"Epoch sequence at {root}")
        chosen = trace[sel["epoch"]-1][sel["weights"]]
        scores = [e[m]["score"] for e in trace for m in ("raw","ema") if e[m]["score"] is not None]
        check(abs(chosen["score"]-sel["score"])<1e-7 and abs(sel["score"]-max(scores))<1e-7
              and abs(sel["score"]-.5*(numbers["srcc"]+numbers["plcc"]-numbers["rmse"]))<1e-6, f"Selected epoch at {root}")
        first = inspect_smoke(sm, pro, train)
        checkpoint = root/"best.pt"
        if checkpoint.is_file():
            check(sha(checkpoint)==meta["checkpoint_sha256"], f"Checkpoint SHA mismatch at {checkpoint}")
        predfile = root/"dev_predictions.csv"
        refs = ref_counts(predfile,meta["dev_predictions_sha256"],dev,styles,meta["mode"],groups)
        wrong = (meta.get("ref_mismatch") or {}).get("matched_preference_win_rate")
        if refs is not None:
            check(abs(sum(refs[0])/refs[1]-wrong)<1e-6,f"Wrong-reference rate differs at {root}")
        tier, degraded = checked_tiers(root,meta,dev,styles,archive)
        late = [e[sel["weights"]]["dev"]["macro"]["srcc"] for e in trace if 16 <= e["epoch"] <= 24]
        name = root.name
        row = dict(root=root,name=name,key=key_for(pro),mode=pro["mode"],variant=pro["variant"],seed=pro["seed"],
                   protocol=pro,style=numbers,smoke=first,best=sel,epochs=len(trace),wrong=wrong,refs=refs,
                   tiers=tier,degraded=degraded,pred=meta["dev_predictions_sha256"],weights=meta["checkpoint_sha256"],
                   checkpoint=checkpoint.is_file(),prediction=predfile.is_file(),
                   late_drop=max(late)-late[-1] if late else None,late_n=len(late))
        if row["pred"] in by_digest:
            prev = by_digest[row["pred"]]
            check((prev["key"],prev["seed"],prev["weights"])==(row["key"],row["seed"],row["weights"]),f"Conflicting copies of {name}")
            if (row["tiers"]=="已核",row["checkpoint"],row["prediction"]) > (prev["tiers"]=="已核",prev["checkpoint"],prev["prediction"]):
                runs.remove(prev)
            else:
                continue
        by_digest[row["pred"]]=row
        runs.append(row)
    return runs,pending


def baselines(dev, styles, groups):
    out = {}
    for mode,names in OLD.items():
        out[mode] = {}
        for name,folder in names.items():
            root=REPO/"results-r01"/folder
            report=read(root/"dev_report.json")
            refs=ref_counts(root/"dev_predictions.csv",report["dev_predictions_sha256"],dev,styles,mode,groups)
            out[mode][name] = dict(root=root,style=summary_metrics(report["dev"]),
                                   wrong=(report["ref_mismatch"] or {}).get("matched_preference_win_rate"),
                                   pred=report["dev_predictions_sha256"],refs=refs)
    return out


def paired_records(data, origin, result, baseline):
    if (data.get("n_source_groups")!=267 or data.get("n_images")!=429 or
            data.get("data",{}).get("dev_id_group_labels_sha256")!=LABEL_SHA or not data.get("candidates")):
        return
    mode = data["mode"]
    aliases = {label:name for label,entry in data["baselines"].items()
               for name,base in baseline[mode].items() if entry["predictions_sha256"]==base["pred"]}
    for entry in data["candidates"].values():
        seeds = entry["seeds"]
        items = [(frozenset([s["predictions_sha256"]]),s["paired_differences"]) for s in seeds]
        items.append((frozenset(s["predictions_sha256"] for s in seeds),entry["paired_differences_of_seed_mean"]))
        for ids,contrasts in items:
            for label,v in contrasts.items():
                if label in aliases:
                    result[ids,aliases[label]] = (v,origin,data["bootstrap"]["samples"])


def find_ci(args, families, base, log):
    records, files = {},set()
    for path in args.paired:
        files.update(path.glob("paired_*.json") if path.is_dir() else [path])
    for path in sorted(files):
        paired_records(read(path),path,records,base)
    if not args.no_compute_ci:
        from types import SimpleNamespace
        from compare_runs import evaluate, LEGACY, RATINGS_FILE
        for mode in OLD:
            candidates=[]
            for key,rr in families.items():
                needed = [frozenset([v["pred"]]) for v in rr] + [frozenset(v["pred"] for v in rr)]
                if rr[0]["mode"]!=mode or not all(r["prediction"] for r in rr):
                    continue
                if any((ids,baseline) not in records for ids in needed for baseline in OLD[mode]):
                    candidates.extend((key,str(r["root"])) for r in rr)
            if not candidates:
                continue
            data=evaluate(SimpleNamespace(mode=mode,manifest=args.manifest,ratings=LEGACY/"data"/RATINGS_FILE,
                          baseline=[(n,str(b["root"])) for n,b in base[mode].items()],candidate=candidates,
                          bootstrap_samples=args.bootstrap_samples,seed=20261120))
            paired_records(data,None,records,base)
    return records


def ref_samples(groups, dev, n):
    import numpy as np
    ordered=sorted(groups,key=groups.get)
    counts={s:0 for s in ordered}
    for g in dev.values():
        counts[g]+=10
    num=[counts[g] for g in ordered]
    size=len(ordered);gen=np.random.default_rng(20261120)
    draws=[]
    for _ in range(n):
        weights=np.bincount(gen.integers(size,size=size),minlength=size)
        draws.append((weights.tolist(),int(weights@num)))
    return draws


def ref_interval(rr, baseline, draws):
    if (not all(r["refs"] for r in rr) or baseline["refs"] is None
            or any(r["refs"][2]!=baseline["refs"][2] for r in rr)):
        return None
    count=baseline["refs"][0]
    delta=[sum(r["refs"][0][i] for r in rr)/len(rr)-b for i,b in enumerate(count)]
    values=sorted(sum(a*b for a,b in zip(w,delta))/n for w,n in draws)
    def q(p):
        i=(len(values)-1)*p; k=int(i);return values[k]+(i-k)*(values[math.ceil(i)]-values[k])
    return [q(.025),q(.975)]


def post_ancestors(runs,indexed):
    parents=[]
    for run in runs:
        predecessor=run
        seen=set()
        while predecessor["variant"]!="post-attention":
            h=predecessor["protocol"]["init_checkpoint_sha256"]
            if h in seen or h not in indexed or indexed[h]["seed"]!=run["seed"]:
                return []
            seen.add(h)
            predecessor=indexed[h]
        parents.append(predecessor)
    return parents


def nr_stage_comparisons(args,families,indexed,log):
    out=[]
    if args.no_compute_ci:
        return out
    for runs in families.values():
        if runs[0]["mode"]!="nr" or runs[0]["variant"]=="post-attention" or {r["seed"] for r in runs}!=SEEDS:
            continue
        parents=post_ancestors(runs,indexed)
        if not parents or not all(r["prediction"] for r in [*parents,*runs]):
            continue
        import numpy as np
        from compare_runs import (LEGACY, RATINGS_FILE, read_labels, load_run, metric_array, metric_dict,
                                  metric_deltas, resample, summarize)
        ids,groups,truth,manifest_sha=read_labels(args.manifest,LEGACY/"data"/RATINGS_FILE)
        arms=[load_run(r["root"],"nr",ids,truth,manifest_sha) for r in [*parents,*runs]]
        draws,_=resample(truth,truth,[a.predictions for a in arms],groups,samples=args.bootstrap_samples,seed=20261120)
        n=len(runs)
        mean=lambda arm: metric_dict(np.stack([metric_array(r.absolute) for r in arm]).mean(axis=0))
        point=metric_deltas(mean(arms[n:]),mean(arms[:n]))
        report=summarize((draws[n:]-draws[:n]).mean(axis=0),point,.95)
        out.append((family_name(runs[0]),report["macro"]))
        log.append("NR_STAGE_DELTA "+json.dumps({"contrast":"mid_minus_seed_matched_post_attention",
                   "candidates":[r["pred"] for r in runs],"baselines":[r["pred"] for r in parents],
                   "groups":267,"samples":args.bootstrap_samples,"seed":20261120,"results":report},ensure_ascii=False))
    return out


def family_name(run):
    p=run["protocol"]
    return (f'{run["mode"].upper()} {run["variant"]} λ{p["plcc_weight"]:g} {p["rank_loss"]} '
            f'Q{p["plcc_queue_size"]}'+(" 裁切" if p["crop"] else "")
            +(f' 参考项{p["reference_rank_weight"]:.2f}' if p["reference_rank_weight"] else ""))


def stage_gate(rr, point, wrong, refci, indexed):
    if {r["seed"] for r in rr} != SEEDS:
        return "待规定三种子复核"
    if not all(r["prediction"] for r in rr):
        return "三种子逐图预测待核"
    if not all(r["smoke"]["passed"] for r in rr):
        return "首步约束未通过"
    r=rr[0]; mode=r["mode"]
    if r["variant"]=="post-attention":
        if mode=="nr":
            passed=point["srcc"]>.8780 and point["rmse"]<.1100
            return "1.1 三种子数值达标" if passed else "1.1 三种子未达标"
        passed=point["srcc"]>.8731 and point["plcc"]>.8882 and point["rmse"]<.1103
        return "1.1 数值达标，晚期曲线待判读" if passed else "1.1 三种子未达标"
    if mode=="fr":
        if wrong is None:return "1.2 待参考对照"
        if point["srcc"]<.878 or wrong<=indexed["old_fr_wrong"]:
            return "1.2 三种子未达标"
        return ("1.2 风格达标，参考提升区间高于零" if refci and refci[0]>0
                else "1.2 风格达标，参考提升待区间支持")
    parents=post_ancestors(rr,indexed)
    if not parents:
        return "1.2 待同种子 1.1 对照"
    passed=point["srcc"]>avg([p["style"]["srcc"] for p in parents]) and point["rmse"]<avg([p["style"]["rmse"] for p in parents])
    return "1.2 三种子数值达标" if passed else "1.2 三种子未达标"


def evidence_rows(rr, kind, cis, base, draws, indexed, out, log):
    r=rr[0]; p=r["protocol"]; ids=frozenset(v["pred"] for v in rr)
    point={m:avg([v["style"][m] for v in rr]) for m in (*M,*WEAK)}
    sd={m:statistics.stdev(v["style"][m] for v in rr) if len(rr)>1 else None for m in point}
    wrong=avg([v["wrong"] for v in rr])
    degraded=avg([v["degraded"] for v in rr])
    refci=ref_interval(rr,base["fr"]["R01-b4"],draws) if r["mode"]=="fr" else None
    stage="1.1" if r["variant"]=="post-attention" else "1.2"
    gate=stage_gate(rr,point,wrong,refci,indexed)
    row={"row_type":kind,"stage":stage,"mode":r["mode"],"variant":r["variant"],
         "configuration":family_name(r),"training_config_sha256":r["key"],
         "seeds":",".join(str(v["seed"]) for v in rr),"n_seeds":len(rr),"batch_size":p["batch_size"],
         "budget_epochs":p["epochs"],"plcc_weight":p["plcc_weight"],"queue":p["plcc_queue_size"],
         "rank_loss":p["rank_loss"],"crop":p["crop"],"reference_rank_weight":p["reference_rank_weight"],
         **{k:p[k] for k in ("smooth_l1_beta","warmup_fraction","warmup_start_factor","ema_decay","patience",
                             "precision","dev_precision","eval_batch_size","no_flip")},
         "gate_init":p["gate_init"],"gate":gate,**point,**{m+"_sample_sd":v for m,v in sd.items()},
         "wrong_reference_win":wrong,"wrong_delta_vs_fr_b4":wrong-indexed["old_fr_wrong"] if refci else None,
         "wrong_delta_ci95_low":refci[0] if refci else None,"wrong_delta_ci95_high":refci[1] if refci else None,
         "archive_degraded_status":"不适用" if r["mode"]=="nr" else "已核" if degraded is not None else "待核",
         "archive_degraded_win":degraded,"real_gpu_first_step_all":all(v["smoke"]["passed"] for v in rr),
         "bn_and_frozen_unchanged":all(v["smoke"]["frozen"] for v in rr),
         "gate_convs_with_gradient_update":",".join(str(v["smoke"]["gates"]) for v in rr),
         "selected_epoch":",".join(str(v["best"]["epoch"]) for v in rr),
         "selected_weights":",".join(v["best"]["weights"] for v in rr),
         "completed_epochs":",".join(str(v["epochs"]) for v in rr),
         "epoch16_24_observed":",".join(str(v["late_n"]) for v in rr),
         "epoch16_24_selected_weight_srcc_peak_minus_last":",".join(fixed(v["late_drop"],6) for v in rr),
         "checkpoint_locally_verified":all(v["checkpoint"] for v in rr),
         "prediction_locally_verified":all(v["prediction"] for v in rr),
         "run_paths":" | ".join(relative(v["root"],out) for v in rr)}
    bullets=[]
    for b in ("R01-b4","R01-b8","frozen-v1"):
        item=cis.get((ids,b))
        if b not in base[r["mode"]]: status="不适用"
        elif item: status=relative(item[1],out) if item[1] else "verification.log"
        else: status="待核"
        row[b+"_paired_evidence"]=status
        for m in M:
            values=item[0]["macro"][m] if item else {}
            lohi=values.get("interval") or [None,None]
            row[b+"_delta_"+m]=values.get("point_estimate")
            row[b+"_"+m+"_ci95_low"],row[b+"_"+m+"_ci95_high"]=lohi
            if item:
                check(abs(point[m]-base[r["mode"]][b]["style"][m]-values["point_estimate"])<1e-6,
                      "Paired source does not match supplied predictions and baseline")
        if item:
            log.append("PAIRED "+json.dumps({"candidate":row["configuration"],"seeds":row["seeds"],"baseline":b,
                       "groups":267,"samples":item[2],"source":status,"results":item[0]},ensure_ascii=False,allow_nan=False))
        if b in base[r["mode"]]:
            c=item[0]["macro"]["srcc"] if item else {}
            lim=c.get("interval")
            interval=(f'{c["point_estimate"]:+.4f} [{lim[0]:+.4f}, {lim[1]:+.4f}]' if lim else "待核")
            bullets.append((b,interval,
                            link("配对记录",item[1] or out/"verification.log",out) if item else "待核"))
    return row,bullets


def produce(args, stage, out):
    check(sha(args.manifest)==DATA_SHA,"Unexpected split manifest")
    manifest=read(args.manifest);styles=manifest["styles"]
    dev={x["id"]:x["group"] for x in manifest["splits"]["dev"]}
    train={x["id"] for x in manifest["splits"]["train"]}
    groups={g:i for i,g in enumerate(sorted(set(dev.values())))}
    check(len(train)==1529 and len(dev)==429 and len(groups)==267 and len(styles)==10,"Unexpected Omni data grid")
    check(sha(DEV_PAIRS)==DEV_PAIRS_SHA,"Unexpected development reference pairs")
    with DEV_PAIRS.open(encoding="utf-8-sig",newline="") as f:
        archive={r["id"]:r for r in csv.DictReader(f)}
    check({k:r["group"] for k,r in archive.items()}==dev,"Development reference IDs and groups do not match")
    log=[f"Development manifest SHA-256 {DATA_SHA}", "Train 1529. Dev 429. Development clusters 267. Ten calibrated style labels.",
         "Each completed run verified against its own protocol, selected raw/EMA trace, real-batch gradient and frozen-parameter audit.",
         "Paired style intervals use whole source groups and common samples. Source intervals condition on selected runs.",
         f"Reference-win differences use {args.bootstrap_samples} paired whole-source draws, seed 20261120, strict wins across 4290 preferences.",
         f"Development reference pair table SHA-256 {DEV_PAIRS_SHA}. Archived reference SHA and content checked by ID and tier for every measured run."]
    runs,pending=load_runs(args.runs,dev,styles,train,groups,archive,log)
    base=baselines(dev,styles,groups)
    families={}
    for r in sorted(runs,key=lambda v:(v["mode"],v["variant"],family_name(v),v["seed"])):
        family=families.setdefault(r["key"],[])
        check(not any(v["seed"]==r["seed"] for v in family),"Duplicate seed and configuration with distinct predictions")
        family.append(r)
        root=r["root"];sm=r["smoke"]
        artifacts={f:sha(root/f) for f in FILES}
        log.append("RUN "+json.dumps({"run":relative(root,out),"protocol":r["key"],"seed":r["seed"],"sha256":artifacts,
                   "pred_sha256":r["pred"],"pred_verified":r["prediction"],"checkpoint_sha256":r["weights"],
                   "checkpoint_verified":r["checkpoint"],"smoke":sm,"archive_tiers":r["tiers"]},ensure_ascii=False))
    cis=find_ci(args,families,base,log)
    draws=ref_samples(groups,dev,args.bootstrap_samples) if any(v["mode"]=="fr" and v["refs"] for v in runs) else []
    indexed={v["weights"]:v for v in runs};indexed["old_fr_wrong"]=base["fr"]["R01-b4"]["wrong"]
    rows=[]; show=[]; paired=[]; gates=[]
    for rr in families.values():
        blocks=[([r],"run") for r in rr]+([(rr,"seed_mean")] if len(rr)>1 else [])
        for block,kind in blocks:
            row,v=evidence_rows(block,kind,cis,base,draws,indexed,out,log);rows.append(row)
            if kind=="seed_mean" or len(rr)==1:
                show.append(row)
                paired.extend((row,b,ci,source) for b,ci,source in v)
                gates.append(row)
    if not rows:
        raise ValueError("No completed Phase 1.1/1.2 runs with protocol, trace, development report and gradient smoke")
    with (stage/"phase1_1_2_candidates.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    md=["# Style-TOPIQ 开发集实验 · 阶段 1.1–1.2","",
        f"已汇入 {len(runs)} 次正式训练，覆盖 {len(families)} 组配置。完成规定三个种子的配置有 "
        f"{sum(set(x['seed'] for x in rr)==SEEDS for rr in families.values())} 组。"
        f"本地已核对 {sum(r['checkpoint'] for r in runs)} 份最佳权重和 {sum(r['prediction'] for r in runs)} 份逐图预测的 SHA-256。"
        "开发集为 429 张、267 个来源组，评测目标是经校准的十个画像偏好分。"
        "同源、同目标风格的独立真人多候选盲选仍待验证。"]
    for row in show:
        if row["row_type"]!="seed_mean" or row["n_seeds"]!=3 or row["variant"]!="mid-bridge":
            continue
        if row["mode"]=="nr":
            md+=["",f"NR 解冻中段后，三种子均值为 SRCC {row['srcc']:.6f}、PLCC {row['plcc']:.6f}、RMSE {row['rmse']:.6f}。"
                 + (f"相对历史 b8，SRCC 提高 {row['R01-b8_delta_srcc']:.6f} "
                    f"[{row['R01-b8_srcc_ci95_low']:.6f}, {row['R01-b8_srcc_ci95_high']:.6f}]。"
                    if row["R01-b8_srcc_ci95_low"] is not None else "")]
        elif row["reference_rank_weight"] and row["archive_degraded_win"] is not None:
            md+=["",f"FR 解冻中段，并给跨源参考排序项 {row['reference_rank_weight']:.2f} 权重后，"
                 f"三种子纯风格宏 SRCC 为 {row['srcc']:.6f}，{('达到' if row['srcc']>=.878 else '低于')} 0.878 门槛。"
                 f"正确参考胜过跨源错配的比例为 {pct(row['wrong_reference_win'])}，胜过同源降质的比例为 {pct(row['archive_degraded_win'])}。"]
    md+=["", "## 历史开发集参照","",
        "| 模型 | 宏 SRCC | 宏 PLCC | 宏 RMSE | Ghibli SRCC | Origami SRCC | 3D_Chibi SRCC | 正确参考胜率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode,bb in base.items():
        for b,e in bb.items():
            tag=link(f"{mode.upper()} {b}",e["root"]/"dev_report.json",out)
            md.append("| "+" | ".join([tag,*[fixed(e["style"][m]) for m in (*M,*WEAK)],pct(e["wrong"]) if mode=="fr" else "—"])+" |")
    md += ["","旧 NR 与 FR 的 b4 训练预算为 12 轮，b8 为 24 轮。FR b4 是 R02 的纯风格基座。"
           "FR 1.1 门槛分别取自两个 FR 对照的优势项。",
           "","本表的 1.1 使用 batch 32，24 轮至多 1,128 次参数更新。历史 batch 8 的 24 轮为 4,608 次更新。"
           "等优化步数的对照预设上限为 batch 32 的 98 轮、4,606 次更新，实际步数受早停影响。"
           "该实验单独汇报。"+link("步数对照协议",HERE/"protocol.md",out)+" · "
           +(link("补充报告",HERE/"step_budget_report.md",out) if (HERE/"step_budget_report.md").is_file() else "`step_budget_report.md`")
           +" · "+(link("步数配对结果",HERE/"paired_step_budget.json",out) if (HERE/"paired_step_budget.json").is_file()
                   else "`paired_step_budget.json`"),"","## 候选与重复训练","",
           "多种子行给出种子均值及样本标准差。单种子为初筛值。每个种子的完整指标和校验状态见"
           +link("候选 CSV",out/"phase1_1_2_candidates.csv",out)+"。",
           "","| 配置 | 种子数 | 宏 SRCC | 宏 PLCC | 宏 RMSE | Ghibli | Origami | 3D_Chibi | 正确胜错配 | 正确胜归档降质 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in show:
        vals=[fixed(row[m])+(f' ± {row[m+"_sample_sd"]:.4f}' if row[m+"_sample_sd"] is not None else "") for m in (*M,*WEAK)]
        md.append("| "+" | ".join([row["configuration"],str(row["n_seeds"]),*vals,
                  pct(row["wrong_reference_win"]) if row["mode"]=="fr" else "—",
                  pct(row["archive_degraded_win"]) if row["mode"]=="fr" else "—"])+" |")
    post=sum(r["variant"]=="post-attention" for r in runs)
    mid=sum(r["variant"]=="mid-bridge" for r in runs)
    layer4=sum(r["variant"]=="mid-bridge-layer4" for r in runs)
    md+=["",f"1.1 已完成 {post} 次后段训练。1.2 已完成 {mid} 次中段训练、{layer4} 次继续解冻 layer4 的训练。"]
    frs=[r for r in runs if r["mode"]=="fr"]
    checked_fr={r["name"] for r in frs if r["tiers"]=="已核"}
    receipt=HERE/"reference-completion.json"
    if receipt.is_file() and {r["name"] for r in frs}==set(read(receipt)["completed_fr"]):
        check(checked_fr==set(read(receipt)["completed_fr"]),"Reference receipt and verified grids disagree")
        log.append(f"REFERENCE_COMPLETION {relative(receipt,out)} {sha(receipt)} checked={len(checked_fr)} "
                   f"image_tier_rows={3*len(dev)*len(checked_fr)}")
    md += ["",f"共 {len(checked_fr)}/{len(frs)} 个 FR 运行已逐图核对三档预测。每个运行含 429 张目标图，"
           "每张的匹配、跨源错配和同源降质参考均按归档 SHA-256 核对。胜率为同一目标、同一画像头的严格胜出比例，平分计入分母。",
           "","## 阶段门槛","",
           "1.1 使用 256×256 后段注意力结构。规定种子为 20261120、20261121、20261122。NR 同时要求三种子均值 SRCC > 0.8780、RMSE < 0.1100。"
           "FR 同时要求 SRCC > 0.8731、PLCC > 0.8882、RMSE < 0.1103，并检查第 16–24 轮过拟合。"
           "每次训练用 0.5 ×（宏 SRCC + 宏 PLCC − 宏 RMSE）选择轮次和 raw/EMA 权重。",
           "","1.2 的 NR 需在宏 SRCC、RMSE 两项优于同种子 1.1 基座。FR 需达到纯风格宏 SRCC ≥ 0.878，"
           "另检验正确参考胜率相对旧 FR b4 的增幅。解冻分支还须通过真实首步核验。"
           "CSV 记录每次训练第 16–24 轮实际覆盖与入选权重序列从区间峰值到末轮的 SRCC 落差。现有协议未预设严重掉点的数值界限。",
           "","| 配置 | 阶段判定 | FR 正确参考胜率相对旧 b4，百分点（95% 区间） |","| --- | --- | ---: |"]
    for row in gates:
        ci=("—" if row["mode"]=="nr" else "待核")
        if row["wrong_delta_ci95_low"] is not None:
            ci=f'{row["wrong_delta_vs_fr_b4"]*100:+.2f} [{row["wrong_delta_ci95_low"]*100:+.2f}, {row["wrong_delta_ci95_high"]*100:+.2f}]'
        md.append(f'| {row["configuration"]} | {row["gate"]} | {ci} |')
    stage_changes=nr_stage_comparisons(args,families,indexed,log)
    if stage_changes:
        md+=["","NR 中段与其各自种子的 1.1 基座在同一批源图上配对，父权重以各运行记录的 SHA-256 核对。"
             "以下为三个种子的平均差及 95% 来源组区间。","",
             "| NR 配置 | Δ 宏 SRCC | Δ 宏 PLCC | Δ 宏 RMSE |","| --- | ---: | ---: | ---: |"]
        for name,macro in stage_changes:
            values=[f'{macro[m]["point_estimate"]:+.4f} [{macro[m]["interval"][0]:+.4f}, {macro[m]["interval"][1]:+.4f}]'
                    for m in M]
            md.append("| "+" | ".join([name,*values])+" |")
    if args.ref_penalty.is_file():
        ref=read(args.ref_penalty)
        current={r["pred"] for r in runs}
        used={v["predictions_sha256"] for k,v in ref.get("input_runs",{}).items()
              if k.startswith(("control-","penalty-"))}
        if (ref.get("status")=="complete_three_seed_comparison" and ref.get("manifest_sha256")==DATA_SHA
                and ref.get("source_groups")==267 and ref.get("bootstrap",{}).get("samples")==2000
                and len(used)==6 and used<=current):
            md+=["","## FR 参考排序项的受控比较","",
                 "两臂按训练种子、相同父权重、训练预算和参考映射配对。"
                 "表中差值为权重 0.05 减去只用匹配参考训练的结果。"
                 "主种子用于发现这组差异，另两个种子的单独复核见"+link("参考排序项配对结果",args.ref_penalty,out)+"。",
                 "","| 指标 | 只用匹配参考 | 参考排序权重 0.05 | 三种子平均差 [95% 来源组区间] |",
                 "| --- | ---: | ---: | ---: |"]
            for k,title in (("srcc","纯风格宏 SRCC"),("plcc","纯风格宏 PLCC"),("rmse","纯风格宏 RMSE"),
                            ("matched_gt_mismatched","正确胜跨源错配，百分点"),("matched_gt_degraded","正确胜同源降质，百分点")):
                metric=ref["paired_contrasts"]["penalty_minus_control"]["metrics"][k]
                values=[ref["arms"][n]["metrics"][k]["estimate"] for n in ("control","penalty")]
                factor=100 if k.startswith("matched_gt") else 1
                places=2 if factor==100 else 4
                interval=metric["source_ci95"]
                delta=(f'{factor*metric["estimate"]:+.{places}f} [{factor*interval[0]:+.{places}f}, {factor*interval[1]:+.{places}f}]'
                       if interval else "待核")
                md.append(f'| {title} | {factor*values[0]:.{places}f} | {factor*values[1]:.{places}f} | {delta} |')
            log.append(f"FR_PENALTY {relative(args.ref_penalty,out)} {sha(args.ref_penalty)}")
            profile_file=HERE/"fr_reference_by_style.csv"
            if profile_file.is_file():
                with profile_file.open(encoding="utf-8-sig",newline="") as f:
                    profile_rows=list(csv.DictReader(f))
                check(len(profile_rows)==len(styles) and {r["profile"] for r in profile_rows}==set(styles)
                      and all(int(r["images"])==429 and int(r["source_groups"])==267 for r in profile_rows),
                      "Reference penalty profile comparison has a different development grid")
                descriptors=[]
                for m,label in (("matched_gt_mismatched","正确胜错配"),("matched_gt_degraded","正确胜降质")):
                    changes=sorted((float(r[m+"_delta"]),r["profile"]) for r in profile_rows)
                    check(abs(avg([v for v,_ in changes])-ref["paired_contrasts"]["penalty_minus_control"]["metrics"][m]["estimate"])<1e-8,
                          "Reference penalty profile comparison does not reproduce macro results")
                    lo,hi=changes[0],changes[-1]
                    descriptors.append(f"{label}在 {sum(x>0 for x,_ in changes)}/10 个画像上提高，"
                                       f"范围从 {lo[1]} 的 {lo[0]*100:+.2f} 到 {hi[1]} 的 {hi[0]*100:+.2f} 个百分点")
                md+=["","。".join(descriptors)+"。逐画像区间按单个画像计算，未作多重比较校正。"
                     +link("逐画像配对结果",profile_file,out)]
                log.append(f"FR_PENALTY_PROFILES {relative(profile_file,out)} {sha(profile_file)}")
    md+=["","## 267 来源组配对比较","","候选减历史基线。表内为宏 SRCC 差值及 95% 百分位区间。CSV 收录宏 PLCC、RMSE，"
         "配对记录含全部十个画像。按来源组计算的区间反映开发样本抽样波动，三种子间波动在上表单列。",
         "","| 配置 | 种子数 | 基线 | Δ 宏 SRCC [95% 区间] | 逐项记录 |","| --- | ---: | --- | ---: | --- |"]
    for row,b,ci,source in paired:
        md.append(f'| {row["configuration"]} | {row["n_seeds"]} | {b} | {ci} | {source} |')
    md+=["","## 训练约束与真实首步","","逐次训练记录输入真批量、梯度驱动的参数变化、优化器衰减排除检查、"
         "冻结参数、全部缓冲区、53 个 BatchNorm 及未使用的解码器自注意力。"
         "FR 中段的 5 级门控各含 3 个卷积权重。后段训练按协议冻结这些卷积。",
         "","| 运行 | 首批图数 | 有更新的解冻组 | FR 门控首步更新 | 53 BN / 冻结参数 | 首步记录 | 选中轮次 / 已跑轮次 |",
         "| --- | ---: | ---: | ---: | --- | --- | --- |"]
    for run in runs:
        s=run["smoke"];g=f'{s["gates"]}/15' if run["mode"]=="fr" and run["variant"]!="post-attention" else "—"
        md.append("| "+" | ".join([run["name"],str(s["batch"]),str(s["groups"]),g,"已核" if s["frozen"] else "未通过",
              link("通过" if s["passed"] else "未通过",run["root"]/"gradient_smoke.json",out),
              link(f'{run["best"]["epoch"]} {run["best"]["weights"]} / {run["epochs"]}',run["root"]/"dev_trace.json",out)])+" |")
    def settings(key):
        return "、".join(str(v) for v in sorted({r["protocol"][key] for r in runs}))
    md+=["", f"本批实测配置的 Smooth L1 beta 为 {settings('smooth_l1_beta')}，训练真批量为 {settings('batch_size')}。"
        f"从基准学习率的 {settings('warmup_start_factor')} 倍开始预热，预热占优化步数的 {settings('warmup_fraction')}，随后余弦退火。"
        f"EMA 衰减系数为 {settings('ema_decay')}，训练精度为 {settings('precision')}，开发集精度为 {settings('dev_precision')}。"
        "逐项超参及同步几何增强开关可在候选 CSV 与各运行协议中核对。"]
    extra_evidence(md,log,out)
    if pending:
        md+=["","## 尚未完成的运行",""]
        for path,why in pending:
            md.append(f"- {path.name} 等待 {why}。")
            log.append(f"PENDING {relative(path,out)} {why}")
    md+=["","完整的文件摘要和重采样记录见"+link("核验日志",out/"verification.log",out)+"。",""]
    (stage/"step1_2_report.md").write_text("\n".join(md),encoding="utf-8")
    for name in ("phase1_1_2_candidates.csv","step1_2_report.md"):
        log.append(f"OUTPUT {name} {sha(stage/name)}")
    (stage/"verification.log").write_text("\n".join(log)+"\n",encoding="utf-8")


def extra_evidence(md,log,out):
    for path in (HERE/"gate_probe_cpu.json",HERE/"real-smoke/pooling-cuda.json",HERE/"real-smoke/fr-kadid-gradient.json",
                 HERE/"real-smoke/fr-zero-last-gradient.json",HERE/"real-smoke/fr-transfer-gradient.json"):
        if not path.is_file():continue
        d=read(path)
        if "controls" in d:
            items=[]
            for name,v in d["controls"].items():
                counts=[str(len(s["gradient_backed_weights"])) for s in v["steps"]]
                items.append(f'{name} {"→".join(counts)}/15')
            msg="程序化 CPU 输入的门控机制验证中，梯度驱动变化的卷积权重数为 "+ "，".join(items)+"。"
        elif "cases" in d:
            cases=d["cases"];n=sum(c["forward_bits_equal"] and c["backward_bits_equal"] for c in cases)
            msg=f'CUDA 确定性池化修补在 {len(cases)} 个已测尺寸和数据类型组合中，有 {n} 个组合的前向和反向结果均逐位相同。'
        else:
            n=sum(g["gradient_backed_update"] for g in d["weight_pool_convs"].values())
            init=path.stem.removeprefix("fr-").removesuffix("-gradient")
            flag="通过首步约束" if d["passed"] else "未通过首步约束"
            msg=f'独立的 {init} 中段初始化在 {d["real_batch_size"]} 张真实训练图上有 {n}/15 个门控卷积获梯度更新，{flag}。'
        md+=["",msg+link("核验记录",path,out)]
        log.append(f"SUPPORT {relative(path,out)} {sha(path)}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs","--run-dir",action="append",nargs="+",type=Path,metavar="RUN_OR_DIRECTORY")
    p.add_argument("--paired",action="append",nargs="+",type=Path,metavar="PAIRED_JSON_OR_DIRECTORY")
    p.add_argument("--manifest",type=Path,default=HERE/"train_dev.json")
    p.add_argument("--ref-penalty",type=Path,default=HERE/"paired_ref_penalty.json",
                   help="include completed three-seed FR reference penalty comparison if its six prediction digests match")
    p.add_argument("--output","--output-dir",type=Path,required=True)
    p.add_argument("--bootstrap-samples",type=int,default=2000)
    p.add_argument("--no-compute-ci",action="store_true",help="read supplied intervals only and mark missing style CIs pending")
    args=p.parse_args()
    if args.bootstrap_samples<2:p.error("At least two bootstrap draws required")
    args.runs=[v for part in args.runs for v in part] if args.runs else [HERE/"runs"]
    args.paired=[v for part in args.paired for v in part] if args.paired else [HERE]
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out,prefix=".step1-report-") as tmp:
        stage=Path(tmp);produce(args,stage,out)
        for name in ("phase1_1_2_candidates.csv","verification.log","step1_2_report.md"):
            (stage/name).replace(out/name)


if __name__=="__main__":
    main()
