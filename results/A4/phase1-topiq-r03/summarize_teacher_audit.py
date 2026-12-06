"""Recheck both complete spatial teacher audits and write a compact comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from receiver_coco_assets import atomic


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def metrics(values):
    absolute=np.abs(values)
    return dict(n=len(values),mean_signed=float(np.mean(values)),mae=float(np.mean(absolute)),
                rmse=float(np.sqrt(np.mean(values**2))),p50=float(np.quantile(absolute,.50)),
                p95=float(np.quantile(absolute,.95)),p99=float(np.quantile(absolute,.99)),
                maximum=float(np.max(absolute)),n_above_original_limit=int(np.sum(absolute>.001)))


def compare_summary(vals, prior):
    m=metrics(vals)
    require(m.keys()==prior.keys() and all(np.isclose(v,prior[k],atol=1e-12,rtol=0) for k,v in m.items()),
            "Published numerical summary disagrees with per-pair CSV")
    return m


def validate_fit_inputs(folder,features,manifest,rows):
    import fit_spatial_increments as geometry
    import fr_r03_content as fit
    rows={split:sorted(group,key=lambda r:r["id"]) for split,group in rows.items()}
    pairs=fit.load_pairs(rows,fit.ARCHIVE_ROOT)
    require(not {r.group for r in pairs["train"]} & {r.group for r in pairs["dev"]},"Omni source leakage")
    calibration=json.loads((fit.ARCHIVE_ROOT/"content_calibration.json").read_bytes())
    result={}
    for split in ("train","dev"):
        path=features/(split+"_features.npz")
        receipt=json.loads(path.with_suffix(".json").read_bytes())
        require(receipt["teacher_receipt_sha256"]==digest(folder/(split+"_teacher.json"))
                and receipt["teacher_npz_sha256"]==digest(folder/(split+"_teacher.npz")),
                "Merged training panel uses a different spatial audit")
        common=(path,split,rows[split],pairs[split],digest(manifest))
        f0=fit.read_panel(*common,"f0","archive")
        f1=fit.read_panel(*common,"f1","archive")
        spatial,sup=geometry.anchored_panel(*common,calibration)
        ix=[i for i,name in enumerate(f0.names) if not name.endswith("global_cos")]
        require(len(ix)==30 and [f0.names[i] for i in ix]==f1.names[:30]
                and np.array_equal(f0.x.numpy()[:,:,ix],f1.x.numpy()[:,:,:30])
                and np.array_equal(f0.y.numpy(),f1.y.numpy()) and np.array_equal(f0.mask.numpy(),f1.mask.numpy())
                and np.array_equal(f1.x.numpy(),spatial.x.numpy()) and np.array_equal(f1.y.numpy()[:,:3],spatial.y.numpy()[:,:3])
                and not f1.mask.numpy()[:,3:].any() and spatial.mask.numpy().all(),
                "Feature representation, shared archived targets or supervised cells differ across methods")
        result[split]=dict(merged_features_sha256=digest(path),f0_shape=list(f0.x.shape),f1_shape=list(f1.x.shape),
              retained_f0_columns_equal_f1_prefix=30,authoritative_labels_per_target=3,
              total_valid_archived_labels=int(f0.mask.numpy().sum()),spatial_supervision=sup)
    return result


def summarize(folder, manifest, features):
    pin="a055b77732363a302dd59942ffc46dc33814d4228dc80cf56487f1e60e9f4403"
    require(digest(manifest)==pin,"Different train/dev manifest")
    rows=json.loads(manifest.read_bytes())["splits"]
    result={}
    for split in ("train","dev"):
        prefix=folder/(split+"_teacher")
        receipt=prefix.with_suffix(".json")
        meta=json.loads(receipt.read_bytes())
        byid={r["id"]:r for r in rows[split]}
        core=prefix.with_name(prefix.name+"_comparison.csv")
        geom=prefix.with_name(prefix.name+"_geometry_sensitivity.csv")
        require(meta["ids"]==len(byid) and meta["complete"] and meta["manifest_sha256"]==pin
                and digest(core)==meta["comparison_sha256"] and digest(geom)==meta["geometry_sensitivity"]["sensitivity_csv_sha256"]
                and digest(prefix.with_suffix(".npz"))==meta["npz_sha256"],"Missing full audited input or SHA mismatch")
        cells=table(core); geometry=table(geom)
        tiers=meta["tiers"]
        for subset,names in ((cells,tiers[:3]),(geometry,tiers[3:])):
            require(len(subset)==len(byid)*len(names) and {(r["id"],r["tier"]) for r in subset}=={(k,t) for k in byid for t in names}
                    and all(r["source_group"]==byid[r["id"]]["group"] and r["target_sha256"]==byid[r["id"]]["target_sha256"]
                            for r in subset),"Incomplete source or tier coverage")
        errors={}
        for t,archived in meta["statistics"].items():
            rr=[r for r in cells if t=="all" or r["tier"]==t]
            errors[t]={name:compare_summary(np.array([float(r[name]) for r in rr]),m) for name,m in archived.items()}
        g=compare_summary(np.array([float(r["highest_minus_high"]) for r in geometry]),
                          meta["geometry_sensitivity"]["all_geometry"])
        worst=max(cells,key=lambda r:abs(float(r["legacy_high_minus_archived"])))
        worst={k:worst[k] for k in ("id","tier","archived_calibrated_c","legacy_high_c","same_schedule_highest_c","r03_spatial_cls_c")}
        result[split]=dict(n_targets=len(byid),n_source_groups=len({r["group"] for r in rows[split]}),
               archived_triples=errors,geometry=g,worst_original_style_case=worst,
               original_cls_pass=meta["certified"],archive_anchored_geometry_pass=meta["archive_anchored_geometry_stable"],
               archive_low=meta["tau_low"],archive_high=meta["tau_high"],audit_receipt_sha256=digest(receipt),
               core_csv_sha256=digest(core),geometry_csv_sha256=digest(geom),npz_sha256=meta["npz_sha256"],
               source_sha256=meta["legacy_source_sha256"],dino_sha256=meta["dino_sha256"])
    obj=dict(schema="phase14-numerical-teacher-summary-1",manifest_sha256=pin,script_sha256=digest(Path(__file__)),splits=result)
    if features:
        obj["materialized_fit_inputs"]=validate_fit_inputs(folder,features,manifest,rows)
    atomic(folder/"teacher_precision_summary.json",(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode())
    md=["# DINOv2 归档标签复核与几何监督","",
        "历史内容标签先将 DINOv2 CLS 余弦做训练集分位数标定，再截断到 [0,1]。端点只保留截断结果，无法反推出唯一的历史原始余弦。逐图记录同时给出本次三种程序路径得到的原始余弦、校准值和差值，另保留生成像素及输入文件摘要。","",
        "| 分割 | 旧三档比较数 | 原路径 RMSE | 原路径最大误差 | 超过原限 0.001 | 几何比较数 | 几何增量 RMSE | 几何最大差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split,rec in result.items():
        a=rec["archived_triples"]["all"]["legacy_high_minus_archived"];g=rec["geometry"]
        md.append(f"| {split} | {a['n']} | {a['rmse']:.7f} | {a['maximum']:.7f} | {a['n_above_original_limit']} | {g['n']} | {g['rmse']:.7f} | {g['maximum']:.7f} |")
    md+=["","同一输入上分别用原程序风格的 16 张独立编码与 NumPy 点积、相同调度但禁用 TF32，以及成对批量加空间网格的严格 FP32 前向重算。记录包含数值精度和批次布局效应。历史未选降质尝试的批次成员及当时完整运行栈无法从归档恢复，剩余误差的具体成因未获证实。","",
         "原三档复现沿用最大误差 0.001 的门槛。训练和开发中，匹配、错配及降质的连续目标均直接取自归档。仅在几何样本上，采用匹配归档标签加同一图像对几何变换造成的空间混合余弦增量，再按原标定跨度缩放、截断。增量分别用 high 与 highest 精度复算；使用前固定了 RMSE ≤ 0.001、最大差 ≤ 0.005，且两预处理器对首个输入的像素张量须逐位相同。几何结果为机器代理。","",
         "[全部统计与摘要](teacher_precision_summary.json) · [训练三档](train_teacher_comparison.csv) · [开发三档](dev_teacher_comparison.csv) · [训练几何](train_teacher_geometry_sensitivity.csv) · [开发几何](dev_teacher_geometry_sensitivity.csv)",""]
    atomic(folder/"teacher_precision_report.md","\n".join(md).encode())
    print(json.dumps({k:{"original_pass":v["original_cls_pass"],"geometry_pass":v["archive_anchored_geometry_pass"]} for k,v in result.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=Path(__file__).resolve().with_name("train_dev.json"))
    p.add_argument("--features",type=Path,help="Also verify F0/F1 tensors and actual core/geometry training targets")
    a=p.parse_args()
    summarize(a.folder,a.manifest,a.features)
