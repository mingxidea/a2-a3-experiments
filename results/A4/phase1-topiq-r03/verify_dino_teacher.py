"""Audit archived CLS calibration under original and R03 numerical paths; merge only verified spatial features.

Use 'audit' first. Optional --limit writes preview files that cannot be merged.
'merge' binds a COMPLETE teacher audit to the original no-teacher F0/F1 feature panel.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

import fr_r03_features as feature

HERE=Path(__file__).resolve().parent
CORE=feature.ARCHIVED
LIMIT=.001
GEOMETRY_RMSE=.001
GEOMETRY_MAX=.005
SOURCE_SHA={"joint_data.py":"44eb1b4640f06197366d379d345984c1134bef027b8f6100ab638267bf9c8456",
            "extend_tier_c.py":"1cfb3077bf7110a000999bafae4c70f014fc43025b4f3b155496863ae942d297"}
KEYS=("dino_cls","dino_patch4x4_mean","dino_patch_p20","dino_mix")
ROW_KEYS=("id","tier","target_sha256","ref_sha256","target_pixels_sha256","ref_pixels_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def calibrate(raw, calibration):
    return np.clip((raw-calibration["tau_low"])/(calibration["tau_high"]-calibration["tau_low"]),0,1)


def accuracy(diffs):
    values=np.asarray(diffs,dtype=np.float64)
    absolute=np.abs(values)
    return dict(n=len(values),mean_signed=float(values.mean()),mae=float(absolute.mean()),
                rmse=float(np.sqrt(np.mean(values**2))),p50=float(np.median(absolute)),
                p95=float(np.quantile(absolute,.95)),p99=float(np.quantile(absolute,.99)),
                maximum=float(absolute.max()),n_above_original_limit=int((absolute>LIMIT).sum()))


def precision(high):
    torch.set_float32_matmul_precision("high" if high else "highest")
    torch.backends.cudnn.allow_tf32=high
    return dict(matmul=torch.get_float32_matmul_precision(),cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32)


@torch.inference_mode()
def embed_paths(paths,processor,model,device,workers):
    from fr_pairs import read_image
    vectors=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pos in range(0,len(paths),16):
            images=list(pool.map(read_image,paths[pos:pos+16]))
            batch=processor(images=images,return_tensors="pt").to(device)
            vectors.extend(F.normalize(model(**batch).last_hidden_state[:,0].float(),dim=-1).cpu().numpy())
    return vectors


def legacy_cls(records,data,processor,model,args):
    # Legacy target/ref passes sorted by (source group, ID), with unique source references in first-seen order.
    ordered=sorted(records,key=lambda r:(r.group,r.id))
    targets=embed_paths([data.assets[r.target_path][0] for r in ordered],processor,model,args.device,args.workers)
    refs={r.matched_sha256:data.assets[r.matched_path][0] for r in ordered}
    # A limited preview also needs mismatched references whose targets are outside the preview.
    for r in ordered:
        refs.setdefault(r.mismatched_sha256,data.assets[r.mismatched_path][0])
    ref_vectors=dict(zip(refs,embed_paths(list(refs.values()),processor,model,args.device,args.workers),strict=True))
    result={}
    for r,target in zip(ordered,targets,strict=True):
        for t,k in (("matched",r.matched_sha256),("mismatched",r.mismatched_sha256)):
            result[r.id,t]=float(np.sum(target*ref_vectors[k],dtype=np.float32))
    # Historical degraded references were run in successive variant batches. Group identical variant here.
    tgt={r.id:t for r,t in zip(ordered,targets,strict=True)}
    for variant in sorted({r.degraded_variant for r in ordered}):
        part=[r for r in ordered if r.degraded_variant==variant]
        vec=embed_paths([data.cached_path(r) for r in part],processor,model,args.device,args.workers)
        for r,v in zip(part,vec,strict=True):
            result[r.id,"degraded"]=float(tgt[r.id]@v if variant>=6 else np.sum(tgt[r.id]*v,dtype=np.float32))
    return result


@torch.inference_mode()
def spatial(records,data,processor,model,args):
    result={k:[] for k in (*ROW_KEYS,*KEYS)}
    geometry=feature.GEOMETRY[args.split]
    tiers=(*CORE,*geometry)
    pairs=[(0,1),(0,2),(0,3),*((i+4,1) for i in range(len(geometry)))]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0,len(records),args.batch_size):
            current=records[pos:pos+args.batch_size]
            inp=list(pool.map(lambda r:feature.prepare_image(r,data,args.split,args.seed,processor),current))
            pixels=torch.stack([item[2] for item in inp])
            b,views=pixels.shape[:2]
            emb=[t.unflatten(0,(b,views)) for t in feature.teacher_embeddings(model,pixels.flatten(0,1).to(args.device))]
            per_tier=[feature.teacher_pair([t[:,a] for t in emb],[t[:,z] for t in emb]) for a,z in pairs]
            for k in KEYS:
                result[k].extend(torch.stack([row[k] for row in per_tier],1).flatten().cpu().numpy())
            for rec,item in zip(current,inp,strict=True):
                refs={1:rec.matched_sha256,2:rec.mismatched_sha256,3:rec.degraded_png_sha256}
                for tier,(target,ref) in zip(tiers,pairs,strict=True):
                    values=(rec.id,tier,rec.target_sha256,refs[ref],item[1][target],item[1][ref])
                    for k,v in zip(ROW_KEYS,values,strict=True):
                        result[k].append(v)
            if pos%(16*args.batch_size)==0:
                print(f"{args.split} spatial pairs, targets {pos+len(current)}/{len(records)}",flush=True)
    return {k:np.array(v) for k,v in result.items()}


def audit(args):
    from transformers import AutoImageProcessor
    sys.path[:0]=[str(args.repo/"fr-r02"),str(args.repo)]
    records,_,data,calibration,archive,verified=feature.inputs_for(args)
    processor,model,weights=feature.load_teacher(args.dino_dir,calibration,args.device)
    original=AutoImageProcessor.from_pretrained(args.dino_dir,local_files_only=True,trust_remote_code=False)
    from fr_pairs import read_image
    image=read_image(data.assets[records[0].target_path][0])
    pixel_diff=float((original(images=[image],return_tensors="pt")["pixel_values"]-
                      processor(images=[image],return_tensors="pt")["pixel_values"]).abs().max())
    old_precision=precision(True)
    archived_mode=legacy_cls(records,data,original,model,args)
    high_panel=spatial(records,data,processor,model,args) if args.spatial_sensitivity else None
    strict_precision=precision(False)
    strict_mode=legacy_cls(records,data,original,model,args)
    panel=spatial(records,data,processor,model,args)
    by_key={(str(k),str(t)):i for i,(k,t) in enumerate(zip(panel["id"],panel["tier"],strict=True))}
    csv_rows=[]
    for r in records:
        for j,tier in enumerate(CORE):
            key=r.id,tier
            i=by_key[key]
            old,controlled,new=(archived_mode[key],strict_mode[key],float(panel["dino_cls"][i]))
            archived=float(r.content[j]); old_c,controlled_c,new_c=map(float,calibrate(np.array([old,controlled,new]),calibration))
            csv_rows.append({**{k:str(panel[k][i]) for k in ROW_KEYS},"source_group":r.group,"degradation_variant":r.degraded_variant,
                "archived_calibrated_c":archived,"uncensored_legacy_raw_from_label":(calibration["tau_low"]+archived*
                    (calibration["tau_high"]-calibration["tau_low"])) if 0<archived<1 else None,
                "legacy_high_raw":old,"legacy_high_c":old_c,"legacy_high_minus_archived":old_c-archived,
                "same_schedule_highest_raw":controlled,"same_schedule_highest_c":controlled_c,
                "same_schedule_highest_minus_archived":controlled_c-archived,
                "r03_spatial_raw_cls":new,"r03_spatial_cls_c":new_c,"r03_spatial_minus_archived":new_c-archived,
                "precision_effect_c":controlled_c-old_c,"schedule_and_reduction_effect_c":new_c-controlled_c})
    args.output.mkdir(parents=True,exist_ok=True)
    stem=args.split+(f"_preview{args.limit}" if args.limit else "")+"_teacher"
    table=args.output/(stem+"_comparison.csv")
    import io
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=csv_rows[0]);writer.writeheader();writer.writerows(csv_rows)
    feature.atomic(table,lambda h:h.write(buf.getvalue().encode()))
    strata={}
    for tier in (*CORE,"all"):
        rr=[r for r in csv_rows if tier=="all" or r["tier"]==tier]
        strata[tier]={k:accuracy([r[k] for r in rr]) for k in ("legacy_high_minus_archived","same_schedule_highest_minus_archived",
                     "r03_spatial_minus_archived","precision_effect_c","schedule_and_reduction_effect_c")}
    anchored_ok=False
    geometry_info=None
    if high_panel is not None:
        require(all(np.array_equal(panel[k],high_panel[k]) for k in ROW_KEYS),"Numerical paths saw different source pixels")
        delta_span=calibration["tau_high"]-calibration["tau_low"]
        geometry=list(feature.GEOMETRY[args.split])
        geo_rows=[]; targets=np.empty(len(panel["id"]),dtype=np.float32)
        for r in records:
            mid=by_key[r.id,"matched"]; c0=float(r.content[0])
            for j,t in enumerate(CORE):
                targets[by_key[r.id,t]]=r.content[j]
            for t in geometry:
                i=by_key[r.id,t]
                dh=float(high_panel["dino_mix"][i])-float(high_panel["dino_mix"][mid])
                df=float(panel["dino_mix"][i])-float(panel["dino_mix"][mid])
                hi=float(np.clip(c0+dh/delta_span,0.,1.));fp=float(np.clip(c0+df/delta_span,0.,1.))
                targets[i]=fp
                geo_rows.append(dict(id=r.id,tier=t,source_group=r.group,target_sha256=r.target_sha256,ref_sha256=r.matched_sha256,
                                     target_pixels_sha256=str(panel["target_pixels_sha256"][i]),source_pixels_sha256=str(panel["ref_pixels_sha256"][i]),
                                     archived_matched_c=c0,high_delta_raw=dh,highest_delta_raw=df,high_anchored=hi,highest_anchored=fp,
                                     highest_minus_high=fp-hi))
        stats=accuracy([r["highest_minus_high"] for r in geo_rows])
        anchored_ok=stats["rmse"]<=GEOMETRY_RMSE and stats["maximum"]<=GEOMETRY_MAX and pixel_diff==0
        geo_path=args.output/(stem+"_geometry_sensitivity.csv")
        buf=io.StringIO(newline="");writer=csv.DictWriter(buf,fieldnames=geo_rows[0]);writer.writeheader();writer.writerows(geo_rows)
        feature.atomic(geo_path,lambda h:h.write(buf.getvalue().encode()))
        geometry_info=dict(sensitivity_csv_sha256=feature.sha_file(geo_path),all_geometry=stats,
           by_geometry={t:accuracy([r["highest_minus_high"] for r in geo_rows if r["tier"]==t]) for t in geometry},
           criteria={"rmse":GEOMETRY_RMSE,"maximum":GEOMETRY_MAX,"first_processor_pixel_tensor_max_abs":0},
           convention="Three archival targets exactly authoritative; geometry clip(archive_matched + (spatial_mix_geometry-spatial_mix_matched)/(tau_high-tau_low),0,1).",
           stability_threshold_basis="RMSE at most 1% of training SmoothL1 beta .1; individual max at most 1/16 of minimum requested pair-ranking margin .08.",
           clipping_count={s:int((targets==s).sum()) for s in (0,1)})
        panel["archive_anchored_spatial_c"]=targets
        panel["high_precision_dino_mix"]=high_panel["dino_mix"]
    passed=strata["all"]["legacy_high_minus_archived"]["maximum"]<=LIMIT
    artifact=args.output/(stem+".npz")
    feature.atomic(artifact,lambda h:np.savez_compressed(h,**panel))
    rec=dict(schema="fr-r03-teacher-audit-1",split=args.split,complete=args.limit is None,ids=len(records),tiers=list((*CORE,*feature.GEOMETRY[args.split])),
             precision_legacy=old_precision,precision_spatial=strict_precision,seed=args.seed,batch_size=args.batch_size,workers=args.workers,
             original_batch=16,archived_reference_pngs=verified,archive_sha256=archive,dino_sha256=weights,
             tau_low=calibration["tau_low"],tau_high=calibration["tau_high"],archived_labels_used_unchanged=True,
             legacy_source_sha256=SOURCE_SHA,manifest_sha256=feature.sha_file(args.manifest),
             code_sha256={p.name:feature.sha_file(p) for p in (Path(__file__),Path(feature.__file__))},
             versions={p:importlib.metadata.version(p) for p in ("torch","Pillow","transformers","numpy","safetensors")},
             device=str(args.device),device_name=torch.cuda.get_device_name(args.device) if torch.device(args.device).type=="cuda" else "cpu",
             original_processor_class=type(original).__name__,r03_processor_class=type(processor).__name__,
             first_target_processor_pixel_tensor_max_abs=pixel_diff,legacy_variant_packing="grouped by chosen variant; archived unsuccessful trial membership unavailable",
             criteria={"legacy_high_vs_archived_max_abs_calibrated":LIMIT,"all_three_tiers_required":True},
             certified=passed,archive_anchored_geometry_stable=anchored_ok,geometry_sensitivity=geometry_info,
             statistics=strata,comparison_sha256=feature.sha_file(table),npz_sha256=feature.sha_file(artifact))
    feature.save_json(args.output/(stem+".json"),rec)
    print(f"{stem} certified={passed} legacy/highest/spatial max calibrated error "
          f"{strata['all']['legacy_high_minus_archived']['maximum']:.7g}/"
          f"{strata['all']['same_schedule_highest_minus_archived']['maximum']:.7g}/"
          f"{strata['all']['r03_spatial_minus_archived']['maximum']:.7g}",flush=True)
    return rec


def merge(args):
    base_path,teacher_path=args.base_features,args.teacher
    info=json.loads(teacher_path.with_suffix(".json").read_bytes())
    anchored=args.action=="merge-anchored"
    require(info.get("schema")=="fr-r03-teacher-audit-1" and info["complete"] and
            (info.get("archive_anchored_geometry_stable") if anchored else info["certified"]),
            "Teacher audit failed the requested role-specific criterion; see its CSVs and receipt")
    if anchored:
        require(info["geometry_sensitivity"]["sensitivity_csv_sha256"]==
                feature.sha_file(teacher_path.with_name(teacher_path.stem+"_geometry_sensitivity.csv")),
                "Missing or changed two-precision geometry sensitivity evidence")
    require(info["npz_sha256"]==feature.sha_file(teacher_path) and info["comparison_sha256"]==
            feature.sha_file(teacher_path.with_name(teacher_path.stem+"_comparison.csv")),"Teacher or diagnostic bytes changed")
    base_receipt=json.loads(base_path.with_suffix(".json").read_bytes())
    require(base_receipt["npz_sha256"]==feature.sha_file(base_path),"Base features differ from their own receipt")
    with np.load(base_path,allow_pickle=False) as b,np.load(teacher_path,allow_pickle=False) as t:
        pro=json.loads(str(b["protocol_json"].item()))
        require(pro["complete_split"] and not pro["dino_sha256"] and pro["split"]==info["split"] and pro["sample_count"]==info["ids"]
                and pro["manifest_sha256"]==info["manifest_sha256"] and pro["archive_sha256"]==info["archive_sha256"]
                and pro["seed"]==info["seed"] and pro["tiers"]==info["tiers"],"Mismatched feature definitions")
        for name in ROW_KEYS:
            require(np.array_equal(b[name],t[name]),f"Base and spatial teacher disagree on {name}")
        require(all(np.isfinite(t[k]).all() for k in KEYS) and np.allclose(t["dino_mix"],
                .5*t["dino_cls"]+.35*t["dino_patch4x4_mean"]+.15*t["dino_patch_p20"],rtol=0,atol=2e-6),"Invalid spatial teacher")
        merged={k:b[k] for k in b.files if k!="protocol_json"}
        merged.update({k:t[k] for k in KEYS})
        if anchored:
            targets=t["archive_anchored_spatial_c"]
            mask=b["archive_mask"]
            require(np.isfinite(targets).all() and np.array_equal(targets[mask],b["archived_c"][mask].astype(np.float32)),
                    "Anchored targets must preserve all original archived labels on their float32 training representation")
            merged["archive_anchored_spatial_c"]=targets
            merged["high_precision_dino_mix"]=t["high_precision_dino_mix"]
    pro["code_sha256"].update(info["code_sha256"])
    pro.update(dino_sha256=info["dino_sha256"],dino_teacher="FP32 R03 spatial teacher, .5 CLS + .35 grid + .15 patch p20; raw cosine",
               dino_archive_validation=info["criteria"],dino_cross_precision_adapter="fr-r03-teacher-audit-1")
    if anchored:
        pro.update(teacher_role="archive-anchored-spatial-increments",legacy_cls_reproduction_pass=info["certified"],
                   geometry_target_formula=info["geometry_sensitivity"]["convention"],
                   spatial_stability_criteria=info["geometry_sensitivity"]["criteria"])
    obj=feature.canonical(pro)
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/(info["split"]+"_features.npz")
    require(path.resolve() not in (base_path.resolve(),teacher_path.resolve()),"Write merged features into a distinct directory")
    feature.atomic(path,lambda h:np.savez_compressed(h,protocol_json=np.asarray(obj),**merged))
    feature.save_json(path.with_suffix(".json"),dict(protocol_sha256=hashlib.sha256(obj.encode()).hexdigest(),
        npz_sha256=feature.sha_file(path),rows=len(merged["id"]),ids=info["ids"],base_features_sha256=base_receipt["npz_sha256"],
        teacher_receipt_sha256=feature.sha_file(teacher_path.with_suffix(".json")),teacher_npz_sha256=info["npz_sha256"],
        archived_calibrated_cls_max_absolute_error=info["statistics"]["all"]["r03_spatial_minus_archived"]["maximum"],
        archived_pipeline_reproduction_maximum=info["statistics"]["all"]["legacy_high_minus_archived"]["maximum"],
        archive_cls_original_gate_pass=info["certified"],teacher_role=pro.get("teacher_role","direct-spatial"),
        geometry_stability=info.get("geometry_sensitivity")))
    print(f"Verified merged {info['split']}: {path}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(required=True,dest="action")
    a=sub.add_parser("audit");m=sub.add_parser("merge");n=sub.add_parser("merge-anchored")
    for name in ("repo","asset-root","manifest","degraded-cache","dino-dir","output"):
        a.add_argument("--"+name,type=Path,required=True)
    a.add_argument("--split",choices=("train","dev"),required=True)
    a.add_argument("--batch-size",type=int,default=4)
    a.add_argument("--workers",type=int,default=4)
    a.add_argument("--seed",type=int,default=20261120)
    a.add_argument("--device",default="cuda")
    a.add_argument("--limit",type=int)
    a.add_argument("--spatial-sensitivity",action="store_true",help="also measure same-geometry numerical stability under tensor-core and highest precision")
    for name in ("base-features","teacher","output"):
        m.add_argument("--"+name,type=Path,required=True)
        n.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if args.action.startswith("merge"):
        merge(args)
    else:
        require(args.batch_size>0 and args.workers>0,"Positive batch size and worker count required")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        torch.manual_seed(args.seed);torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        result=audit(args)
        if not result["certified"] and not (args.spatial_sensitivity and result["archive_anchored_geometry_stable"]):
            raise SystemExit(2)
