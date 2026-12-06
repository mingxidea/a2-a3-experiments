"""Compare frozen Kodak predictions on matched identities, references, crops and rate pairs."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from kodak_final import COLS, write_json
from kodak_inputs import (CONDITIONS, CROP_SHA, OLD, PAIRED_SHA, PHASE0, RATES, SOURCES, SPATIAL_SHA,
                          STYLES, checked, digest, read_checked_json, source_next, stable_sha)
from fill_official_topiq import save_csv, write_atomic
from shortcut_audit import (ORDER_SHA, SHAPE, SCORES_SHA, SourceBootstrap, compare, grid, head_scores, load_scores, numeric,
                            per_source, rate_analysis, read_csv, style_varying, target_head)

STYLE_COLS = {"nr_r03":"nr_r03_prediction_","fr_r03_style":"fr_r03_style_prediction_",
              "fr_r03_joint":"fr_r03_joint_prediction_"}
PROXIES = ("dino_cls","dino_patch4x4_mean","dino_patch_p20","dino_mix")
BOOT_SEED = 20261120


def load_conditions(file, sha, rows, refs, calibration):
    raw = read_csv(file,sha)
    indexed = {(r["id"],r["condition"]):r for r in raw}
    if len(raw)!=len(indexed) or set(indexed)!={(r["id"],c) for r in rows for c in CONDITIONS}:
        raise ValueError("Expected 1920 scores for each of four distinct conditions")
    scores = {}
    for condition in CONDITIONS:
        ordered = [indexed[(r["id"],condition)] for r in rows]
        for a,b in zip(rows,ordered,strict=True):
            ref = source_next(a["source"]) if condition=="mismatched" else a["source"]
            if (any(a[k]!=b[k] for k in ("id","source","style","tag","asset_set","image_sha256","reference_sha256"))
                    or b["evaluated_reference_source"]!=ref or b["evaluated_reference_sha256"]!=refs[ref]):
                raise ValueError(f"Condition uses different target or reference identity: {a['id']}")
        arrays = {name:head_scores(ordered,prefix) for name,prefix in STYLE_COLS.items()}
        content = numeric(ordered,["fr_r03_content_prediction"],SHAPE,0.,1.)
        raw_style = arrays["fr_r03_style"]
        penalty = np.maximum(0,np.asarray(calibration["anchors"])-content[...,None])*np.asarray(calibration["alphas"])
        # Algebraic form of sigmoid(logit(raw) - penalty); also valid for exact 0/1.
        expected = raw_style/(raw_style+(1-raw_style)*np.exp(penalty))
        if not np.allclose(expected,arrays["fr_r03_joint"],rtol=0,atol=2e-6):
            raise ValueError("Joint scores do not reproduce the frozen per-style unilateral penalty")
        arrays["fr_r03_content"]=content
        scores[condition]=arrays
    if not np.array_equal(scores["intact"]["nr_r03"],scores["mismatched"]["nr_r03"]):
        raise ValueError("NR scores changed when only the external reference changed")
    return scores


def paired(margins, bootstrap, contrasts):
    first = next(iter(margins.values()))
    eligible = np.ones_like(first,dtype=bool)
    report = compare(margins,eligible,bootstrap,contrasts=contrasts)
    totals = per_source(eligible)
    for name,val in margins.items():
        report["metrics"][name]["mean_score_margin"]=bootstrap.ratio(per_source(val),totals)
    return report


def condition_contrasts(scores, bootstrap):
    result = {}
    for condition in CONDITIONS[1:]:
        if condition=="mismatched":
            contrasts=[("fr_r03_joint","fr_r03_style"),("fr_r03_content","fr_r03_joint")]
        else:
            contrasts=[("fr_r03_joint","fr_r03_style"),("fr_r03_content","fr_r03_joint"),("fr_r03_joint","nr_r03")]
        all_heads={k:a-scores[condition][k] for k,a in scores["intact"].items() if k!="fr_r03_content"}
        margins={k:target_head(v) for k,v in all_heads.items()}
        margins["fr_r03_content"]=scores["intact"]["fr_r03_content"]-scores[condition]["fr_r03_content"]
        result[condition]=dict(target_head_and_content=paired(margins,bootstrap,contrasts),
                               all_ten_heads=paired(all_heads,bootstrap,contrasts),
                               by_target_style={s:paired({k:a[...,j] for k,a in margins.items()},bootstrap,contrasts)
                                                for j,s in enumerate(STYLES)})
    return result


def historical_four(args, rows, refs, scores, bootstrap):
    old_rows=[r for r in rows if r["tag"] in OLD]
    crop=read_csv(args.old_crop,CROP_SHA)
    tiers=read_csv(args.old_tiers,PAIRED_SHA)
    crops={(r["id"],r["condition"]):r for r in crop}
    changes={(r["id"],r["tier"]):r for r in tiers}
    ids={r["id"] for r in old_rows}
    if (len(crop)!=len(crops) or len(tiers)!=len(changes) or
            set(crops)!={(k,c) for k in ids for c in ("intact","crop80","crop50")} or
            set(changes)!={(k,c) for k in ids for c in ("matched","mismatched","degraded")}):
        raise ValueError("Incomplete canonical four-rate archive for target crops or wrong references")
    for r in old_rows:
        for cond in ("matched","mismatched"):
            rr=changes[(r["id"],cond)]
            source=source_next(r["source"]) if cond=="mismatched" else r["source"]
            if rr["reference_source"]!=source or rr["reference_sha256"]!=refs[source]:
                raise ValueError("Historical reference SHA mismatch")
    shape=(24,len(OLD),10)
    old_ix=[RATES.index(t) for t in OLD]
    result={}
    for cond in CONDITIONS[1:]:
        if cond=="mismatched":
            archive,left=changes,"matched"
        else:
            archive,left=crops,"intact"
        def values(label):
            sample=[archive[(r["id"],label)] for r in old_rows]
            out={name:numeric(sample,[prefix+s for s in STYLES],shape+(10,),0,1)
                 for name,prefix in (("fr_r01_style","original_"),("fr_r02_joint","selected_"))}
            if cond=="mismatched":
                out["fr_r02_content"]=numeric(sample,["content_prediction"],shape,0,1)
            return out
        old_good,old_other=values(left),values(cond)
        all_delta={k:old_good[k]-old_other[k] for k in old_good}
        all_delta.update({k:a[:,old_ix]-scores[cond][k][:,old_ix] for k,a in scores["intact"].items()})
        target={k:target_head(v) if v.ndim==4 else v for k,v in all_delta.items()}
        contrasts=[("fr_r03_style","fr_r01_style"),("fr_r03_joint","fr_r02_joint"),
                   ("fr_r03_content","fr_r02_content"),("fr_r03_joint","fr_r03_style")]
        result[cond]=dict(target_head_and_content=paired(target,bootstrap,contrasts),
                          all_ten_heads=paired({k:v for k,v in all_delta.items() if v.ndim==4},bootstrap,contrasts))
    return result


def pair_table(path, rows, fields, heads, content, bits):
    indexes=list(combinations(range(8),2))
    arrays={**fields,**{k:target_head(v) for k,v in heads.items()},**content}
    output=[]
    for si,src in enumerate(SOURCES):
        for j,sty in enumerate(STYLES):
            for a,b in indexes:
                lo,hi=rows[(si*8+a)*10+j],rows[(si*8+b)*10+j]
                row=dict(source=src,style=sty,lo_id=lo["id"],hi_id=hi["id"],lo_tag=RATES[a],hi_tag=RATES[b],
                         lo_image_sha256=lo["image_sha256"],hi_image_sha256=hi["image_sha256"],
                         reference_sha256=lo["reference_sha256"],lo_installed_bpp=bits[si,a,j],hi_installed_bpp=bits[si,b,j])
                row.update({name+"_higher_minus_lower":float(x[si,b,j]-x[si,a,j]) for name,x in arrays.items()})
                output.append(row)
    if len(output)!=6720 or len({(r["lo_id"],r["hi_id"]) for r in output})!=6720:
        raise ValueError("Cross-rate pair grid is incomplete")
    save_csv(path,output)


def crop_rate_eval(path, scores, bits, controls, rate, bootstrap):
    """Each row uses the requested style's head, or the scalar content score."""
    axes = {cond:{key:target_head(val) if val.ndim == 4 else val for key,val in array.items()}
            for cond,array in scores.items()}
    intact = axes["intact"]
    output = []
    for tag in (*RATES, "ALL"):
        index = slice(None) if tag == "ALL" else RATES.index(tag)
        images = bits[:,index].size
        if tag == "ALL":
            comparisons = {c:controls[c]["target_head_and_content"]["metrics"] for c in CONDITIONS[1:]}
        else:
            comparisons = {}
            for cond in CONDITIONS[1:]:
                margins = {k:v[:,index]-axes[cond][k][:,index] for k,v in intact.items()}
                comparisons[cond] = paired(margins,bootstrap,())["metrics"]
        for name,values in intact.items():
            item = dict(tag=tag, nominal_bpp=None if tag=="ALL" else int(tag[1:])/1000,
                        mean_installed_bpp=float(bits[:,index].mean()), images=images,
                        source_groups=len(SOURCES), score_axis=name, intact_mean=float(values[:,index].mean()))
            for cond,label in (("crop80","intact_gt_crop80"),("crop50","intact_gt_crop50"),
                               ("mismatched","matched_gt_mismatched")):
                m = comparisons[cond][name]
                item.update({label+"_wins":m["strict_wins"], label+"_ties":m["score_ties"],
                             label+"_rate":m["estimate"], label+"_ci95_lo":m["ci95"][0], label+"_ci95_hi":m["ci95"][1]})
            margin = comparisons["mismatched"][name]["mean_score_margin"]
            item.update(matched_minus_mismatched_mean=margin["estimate"],
                        matched_minus_mismatched_ci95_lo=margin["ci95"][0],
                        matched_minus_mismatched_ci95_hi=margin["ci95"][1])
            cross = rate["metrics"][name] if tag=="ALL" else None
            item.update(cross_rate_proxy="archived_dino_cls" if cross else None,
                        cross_rate_pairs=rate["pairs"] if cross else None,
                        cross_rate_eligible=rate["eligible"] if cross else None,
                        cross_rate_agreeing_pairs=cross["strict_wins"] if cross else None,
                        cross_rate_score_ties=cross["score_ties"] if cross else None,
                        cross_rate_agreement=cross["estimate"] if cross else None,
                        cross_rate_ci95_lo=cross["ci95"][0] if cross else None,
                        cross_rate_ci95_hi=cross["ci95"][1] if cross else None)
            output.append(item)
    save_csv(path,output)


def show_pct(info):
    lo,hi=info["ci95"]
    return f"{info['estimate']:.2%} [{lo:.2%}, {hi:.2%}]"


def markdown(path, result):
    r=result
    primary=r["rate_comparisons"]["archived_dino_cls"]["metrics"]
    condition=r["condition_comparisons"]
    lines=["# 冻结模型的 Kodak24 八档外部验证","",
           "共 24 个源图、十种目标风格、八档码率，1,920 张输出。所有模型与标定系数在本轮 Kodak 推理前冻结。区间按 24 个来源配对重采样 10,000 次。",
           "",f"冻结清单 SHA-256 为 `{r['freeze_sha256']}`。",
           "",("该内容头满足拟合回执中的开发集筛选条件。" if r["content_selection_status"]=="development_pass" else
                "该内容头在开发集仍有未达条件。本次记录预先冻结候选在外部数据上的实际表现。"),"",
           "| 验证项 | 严格胜率或方向一致率 [95% CI] | 预设目标 |","|---|---:|---:|"]
    for label,stat,target in [
            ("完整目标相对 crop80，联合目标画像分",condition["crop80"]["target_head_and_content"]["metrics"]["fr_r03_joint"],.75),
            ("完整目标相对 crop50，联合目标画像分",condition["crop50"]["target_head_and_content"]["metrics"]["fr_r03_joint"],.88),
            ("跨码率内容分与历史 DINO CLS 同向",primary["fr_r03_content"],.78),
            ("跨码率联合目标画像分与历史 DINO CLS 同向",primary["fr_r03_joint"],.65)]:
        lines.append(f"| {label} | {show_pct(stat)} | ≥ {target:.0%} |")
    lines += ["","| 模型分数 | 6,720 对跨码率与历史 DINO CLS 同向 [95% CI] |",
              "|---|---:|"]
    for name in ("nr_r01","nr_r03","fr_r02_joint","fr_r03_style","fr_r03_joint","fr_r02_content","fr_r03_content","bitrate_only"):
        lines.append(f"| {name} | {show_pct(primary[name])} |")
    selectivity=r["style_selectivity"]
    lines += ["","同一源图和码率下，固定一个画像，将对应风格的输出与其余九种风格逐一比较。"
              "八档共 17,280 对，模型打平记半胜。这里沿用历史 Kodak 的目标风格对其他版本口径。","",
              "| 模型 | 目标风格输出胜率 [95% CI] |","|---|---:|"]
    for name in ("nr_r01","nr_r03","fr_r02_joint","fr_r03_style","fr_r03_joint"):
        lines.append(f"| {name} | {show_pct(selectivity['metrics'][name])} |")
    lines += ["","| 目标 bpp | NR 目标画像均分 | FR 纯风格均分 | FR 内容均分 | FR 联合目标画像均分 |","|---:|---:|---:|---:|---:|"]
    for tag in RATES:
        rate=r["mean_scores_by_rate"][tag]
        lines.append(f"| {int(tag[1:])/1000:.3f} | "+" | ".join(f"{rate[k]:.4f}" for k in
                     ("nr_r03","fr_r03_style","fr_r03_content","fr_r03_joint"))+" |")
    lines += ["","| 参考与裁切 | R03 纯风格 | R03 内容 | R03 联合 |","|---|---:|---:|---:|"]
    for cond,label in (("mismatched","正确参考优于固定错配"),("crop80","完整图优于 crop80"),("crop50","完整图优于 crop50")):
        v=condition[cond]["target_head_and_content"]["metrics"]
        lines.append("| "+label+" | "+" | ".join(show_pct(v[k]) for k in ("fr_r03_style","fr_r03_content","fr_r03_joint"))+" |")
    lines += ["","| 旧四档可配对的 R02→R03 比较 | 联合胜率差 [95% CI] |","|---|---:|"]
    for cond in CONDITIONS[1:]:
        delta=r["historical_four_rate_conditions"][cond]["target_head_and_content"]["paired_differences"]["fr_r03_joint_minus_fr_r02_joint"]
        lines.append(f"| {cond} | {show_pct(delta)} |")
    lines += ["","同源同风格的每个 28 组码率组合各出现一次。跨码率主参照为同一份历史 DINOv2 CLS，DINO 相等的对排除，模型打平计零。完整、裁切、错配使用同一来源抽样。错配固定为下一张 Kodak 原图，裁切仅改变输出图。",
              "","自动方向一致率衡量相对 DINO 的内容排序。目标用户对同一风格多候选的偏好，需要独立真人盲选数据验证。",
              "","[逐档裁切、错配和跨码率摘要](crop_rate_eval.csv) · [完整逐图分数](kodak_intact.csv) · [裁切与错配分数](kodak_conditions.csv) · [跨码率逐对差值](kodak_rate_pairs.csv) · [分画像、参考和配对差值区间](kodak_report.json)"]
    write_atomic(path,"\n".join(lines)+"\n")


def run(args):
    receipt=read_checked_json(args.run/"inference_receipt.json",args.inference_receipt_sha256)
    freeze=read_checked_json(args.freeze,args.freeze_sha256)
    if (receipt["freeze_sha256"]!=args.freeze_sha256 or freeze.get("schema")!="a4-evaluation-freeze-v1"
            or freeze.get("status")!="locked" or freeze.get("styles")!=list(STYLES)):
        raise ValueError("Inference and evaluation freeze identities differ")
    p=read_checked_json(args.run/"protocol.json",receipt["protocol_file_sha256"])
    identity=dict(p); key=identity.pop("protocol_sha256")
    if (p["freeze_sha256"]!=args.freeze_sha256 or key!=stable_sha(identity) or key!=receipt["protocol_sha256"]
            or receipt["rows"]!=1920 or receipt["condition_rows"]!=7680):
        raise ValueError("Incomplete frozen inference protocol")
    a=receipt["outputs_sha256"]
    rows,refs,bits,historical_cls,heads,content=load_scores(args.inventory,args.run/"kodak_intact.csv",a["kodak_intact.csv"])
    scores=load_conditions(args.run/"kodak_conditions.csv",a["kodak_conditions.csv"],rows,refs,p["calibration"])
    for name,arr in scores["intact"].items():
        if not np.array_equal(arr,heads[name] if name in heads else content[name]):
            raise ValueError("Intact and condition tables disagree")
    spatial=grid(read_csv(args.spatial,SPATIAL_SHA))
    if any(any(s[k]!=r[k] for k in ("id","image_sha256","reference_sha256")) for s,r in zip(spatial,rows,strict=True)):
        raise ValueError("DINO comparison identifiers differ")
    proxies={name:numeric(spatial,[name],SHAPE,-1,1) for name in PROXIES}
    proxies={"archived_dino_cls":historical_cls,**proxies}
    boot=SourceBootstrap(10000,BOOT_SEED)
    rate={}
    for name,proxy in proxies.items():
        summary,conflict=rate_analysis(heads,content,bits,proxy,boot)
        if summary["pairs"]!=6720:
            raise ValueError("Unexpected rate comparison count")
        rate[name]={**summary,"conflict":conflict}
    primary=rate["archived_dino_cls"]
    archived_counts={"nr_r01":3109,"fr_r02_joint":3255,"fr_r02_content":4468}
    if primary["eligible"]!=6720 or any(primary["metrics"][k]["strict_wins"]!=n for k,n in archived_counts.items()):
        raise ValueError("Archived eight-rate baseline counts do not match the published source-paired table")
    pair_path=args.run/"kodak_rate_pairs.csv"
    pair_table(pair_path,rows,proxies,heads,content,bits)
    controls=condition_contrasts(scores,boot)
    rate_path=args.run/"crop_rate_eval.csv"
    crop_rate_eval(rate_path,scores,bits,controls,primary,boot)
    result=dict(freeze_sha256=args.freeze_sha256,inference_receipt_sha256=args.inference_receipt_sha256,
                content_dev_eligible=p["calibration"]["dev_eligible"],content_selection_status=p["calibration"]["selection_status"],
                bootstrap=dict(unit="Kodak source, resampled jointly for all compared scores",groups=24,draws=10000,seed=BOOT_SEED),
                source_sha256=dict(eight_rate=SCORES_SHA,spatial=SPATIAL_SHA,old_crop=CROP_SHA,old_tiers=PAIRED_SHA,
                                   historical_rate_direction_table=ORDER_SHA,
                                   per_pair=digest(pair_path),crop_rate_eval=digest(rate_path),report_code=digest(Path(__file__))),
                condition_comparisons=controls,rate_comparisons=rate,style_selectivity=style_varying(rows,heads,boot),
                historical_four_rate_conditions=historical_four(args,rows,refs,scores,boot))
    all_scores={**{k:target_head(v) for k,v in heads.items()},**content}
    result["mean_scores_by_rate"]={tag:{k:float(v[:,i].mean()) for k,v in all_scores.items()}
                                   for i,tag in enumerate(RATES)}
    result["mean_scores_by_requested_style"]={s:{k:float(v[:,:,i].mean()) for k,v in all_scores.items()}
                                               for i,s in enumerate(STYLES)}
    tests=(("crop80_joint",controls["crop80"]["target_head_and_content"]["metrics"]["fr_r03_joint"],.75),
           ("crop50_joint",controls["crop50"]["target_head_and_content"]["metrics"]["fr_r03_joint"],.88),
           ("rate_content",rate["archived_dino_cls"]["metrics"]["fr_r03_content"],.78),
           ("rate_joint",rate["archived_dino_cls"]["metrics"]["fr_r03_joint"],.65))
    result["preregistered_targets"]={n:dict(estimate=s["estimate"],threshold=t,met=s["estimate"]>=t) for n,s,t in tests}
    write_json(args.run/"kodak_report.json",result)
    markdown(args.run/"kodak_report.md",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("run","freeze","inventory","old-crop","old-tiers"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--freeze-sha256",required=True)
    p.add_argument("--inference-receipt-sha256",required=True)
    p.add_argument("--spatial",type=Path,default=PHASE0/"dino_spatial_eight_rates.csv")
    run(p.parse_args())
