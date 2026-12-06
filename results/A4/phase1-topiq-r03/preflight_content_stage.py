"""Load the isolated data and an existing FR run end to end without fitting, ranking or selecting anything."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import fit_isolated_inputs as isolated
import fit_spatial_increments as geometry
import fr_r03_content as fit
from receiver_coco_assets import atomic


def check(base,features,output):
    args=SimpleNamespace(manifest=fit.HERE/"train_dev.json",ratings=isolated.PROJECTION,archive=fit.ARCHIVE_ROOT,base_run=base)
    rows,pairs,truth,style,info,manifest_sha=isolated.inputs(args)
    isolated.require(info["checkpoint_sha256"]==fit.digest(base/"best.pt"),"Referenced checkpoint has different bytes")
    summary=dict(kind="read-only deployment preflight; existing candidate only",base_candidate=base.name,
                 base_checkpoint_sha256=info["checkpoint_sha256"],three_tier_development_sha256=info["three_tier_style_sha256"],
                 pure_style_label_shape=list(truth.shape),base_prediction_shape=list(style.shape),n_numeric_label_cells=int(truth.size),
                 label_projection_sha256=isolated.PROJECTION_SHA,label_export_receipt_sha256=fit.digest(isolated.PROJECTION.with_suffix(".json")),
                 original_ratings_source_sha256=isolated.SOURCE_SHA,manifest_sha256=manifest_sha,
                 candidate_training=False,formal_selection=False,splits={})
    calibration=json.loads((fit.ARCHIVE_ROOT/"content_calibration.json").read_bytes())
    for split in ("train","dev"):
        path=features/(split+"_features.npz")
        common=(path,split,rows[split],pairs[split],manifest_sha)
        f0=fit.read_panel(*common,"f0","archive")
        f1=fit.read_panel(*common,"f1","archive")
        spatial,targets=geometry.anchored_panel(*common,calibration)
        isolated.require(np.array_equal(f0.y,f1.y) and np.array_equal(f1.x,spatial.x)
                         and np.array_equal(f1.y[:,:3],spatial.y[:,:3]) and not f1.mask[:,3:].any()
                         and spatial.mask.all(),"A supervised cell or model input differs")
        summary["splits"][split]=dict(n_ids=len(pairs[split]),n_source_groups=len({r.group for r in pairs[split]}),
            f0=list(f0.x.shape),f1=list(f1.x.shape),authoritative_core_cells=int(f0.mask.sum()),geometry_cells=targets["n_geometry"],
            features_sha256=fit.digest(path),effective_spatial_target_sha256=targets["f32_sha256_in_id_tier_order"])
    control=fit.REPO/"results-fr-r02/fit"
    expected={"a05.csv":"9eb1c7d49d384e62f5e99b913a3e2252d456bb57940cd9552ca5592d81fdca22",
              "original.csv":"5e85bb53f952b80e0ede2c36d1649eff474daa3631b64449179aef0883123ff3"}
    ids=[r.id for r in pairs["dev"]]
    for filename,sha in expected.items():
        scores,scalar,actual=fit.read_tier_scores(control/filename,ids,fit.archive_index(pairs["dev"]))
        isolated.require(actual==sha and scores.shape==(3,429,10) and scalar.shape==(3,429),"Different R02 dev data")
    summary["r02_development_sha256"]=expected
    summary["source_sha256"]={f:fit.digest(fit.HERE/f) for f in
          ("run_content_stage.py","fit_spatial_increments.py","fit_isolated_inputs.py","fr_r03_content.py",Path(__file__).name)}
    atomic(output,(json.dumps(summary,ensure_ascii=False,indent=2)+"\n").encode())
    print(summary["pure_style_label_shape"],summary["base_prediction_shape"],"verified all splits, tiers and two R02 controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","features","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    check(a.base,a.features,a.output)
