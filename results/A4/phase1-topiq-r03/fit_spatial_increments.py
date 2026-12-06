"""Fit isolated R03 archive controls or heads with paired spatial geometry increments.

The archived fit engine, loss, hinge, early stopping and frozen scorer remain the shared
implementations. This entry point sets and independently verifies the actual regression
targets before passing the tensors to that engine.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import fr_r03_content as fit
import fit_isolated_inputs as isolated


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def anchored_panel(path, split, rows, pairs, sha, calibration):
    panel = fit.read_panel(path, split, rows, pairs, sha, "f1", "spatial")
    receipt = json.loads(path.with_suffix(".json").read_bytes())
    protocol = panel.provenance["protocol"]
    require(receipt["npz_sha256"] == panel.provenance["sha256"] and
            receipt["teacher_role"] == protocol["teacher_role"] == "archive-anchored-spatial-increments",
            "Expected a fully audited archive-anchored spatial panel")
    wanted = calibration["dinov2_sha256"]
    for k in ("config.json", "preprocessor_config.json", "model.safetensors"):
        require(protocol["dino_sha256"][k] == wanted[k], "Different frozen spatial teacher")
    stable = receipt["geometry_stability"]
    require(stable["criteria"] == {"rmse": .001, "maximum": .005, "first_processor_pixel_tensor_max_abs": 0}
            and stable["all_geometry"]["rmse"] <= .001 and stable["all_geometry"]["maximum"] <= .005,
            "Spatial supervision outside the prospective two-precision bounds")
    tiers = fit.TIERS[split]
    span = calibration["tau_high"] - calibration["tau_low"]
    with np.load(path, allow_pickle=False) as data:
        index = {(k,t): i for i,(k,t) in enumerate(zip(data["id"].tolist(), data["tier"].tolist(), strict=True))}
        order = np.asarray([[index[r.id,t] for t in tiers] for r in pairs])
        core = np.asarray([r.content for r in pairs], dtype=np.float64)
        def rebuild(name):
            mix = data[name][order].astype(np.float64)
            require(np.isfinite(mix).all() and np.all(np.abs(mix) <= 1.00001), "Invalid frozen spatial cosine")
            geometry = np.clip(core[:,:1] + (mix[:,3:] - mix[:,:1]) / span, 0, 1)
            return np.column_stack((core, geometry))
        strict = rebuild("dino_mix")
        other = rebuild("high_precision_dino_mix")
        effective = strict.astype(np.float32)
        diff = strict[:,3:] - other[:,3:]
        rmse, maximum = np.mean(diff**2)**.5, np.abs(diff).max()
        require(np.array_equal(data["archive_anchored_spatial_c"][order], effective)
                and np.array_equal(effective[:,:3], panel.archive[:,:3].astype(np.float32))
                and abs(rmse - stable["all_geometry"]["rmse"]) < 1e-12
                and abs(maximum - stable["all_geometry"]["maximum"]) < 1e-12,
                "Reconstruction of the archived labels, individual geometry targets or audit statistics failed")
    supervision = {"role": protocol["teacher_role"], "f32_sha256_in_id_tier_order": array_sha(effective),
        "core_f32_sha256": array_sha(effective[:,:3]), "geometry_f32_sha256": array_sha(effective[:,3:]),
        "n_core": int(core.size), "n_geometry": int(diff.size), "two_precision_geometry_rmse": float(rmse),
        "two_precision_geometry_max_abs": float(maximum), "merged_receipt_sha256": fit.digest(path.with_suffix(".json")),
        "teacher_receipt_sha256": receipt["teacher_receipt_sha256"], "teacher_npz_sha256": receipt["teacher_npz_sha256"],
        "historic_cls_gate_pass": receipt["archive_cls_original_gate_pass"]}
    return replace(panel, y=torch.from_numpy(effective), mask=torch.ones(effective.shape, dtype=torch.bool)), supervision


def run(args):
    rows, pairs, labels, style, base, sha = isolated.inputs(args)
    calibration = json.loads((args.archive/"content_calibration.json").read_bytes())
    def load(path, split):
        common=(path,split,rows[split],pairs[split],sha)
        if args.teacher=="spatial":
            require(args.features=="f1","Spatial distillation arm requires F1 features")
            return anchored_panel(*common,calibration)
        panel=fit.read_panel(*common,args.features,"archive")
        core=panel.y.numpy()[:,:3]
        require(np.array_equal(core,panel.archive[:,:3].astype(np.float32))
                and panel.mask[:,:3].all() and not panel.mask[:,3:].any(),"Archive/geometry loss mask changed")
        return panel,{"role":"archive","core_f32_sha256":array_sha(core),"n_core":int(core.size),
                      "n_geometry_continuous":0,"geometry_ranked":True}
    train,train_sup=load(args.train_features,"train")
    dev,dev_sup=load(args.dev_features,"dev")
    require(train.names == dev.names and base["checkpoint_sha256"] and
            all(train.provenance["protocol"][k] == dev.provenance["protocol"][k]
                for k in ("dino_sha256", "backbone", "code_sha256")),
            "Frozen identities differ between train and development")
    configuration = {k:getattr(args,k) for k in ("seeds","epochs","patience","batch_size","hidden","learning_rate",
                     "rank_weights","anchor_quantile","alpha","strength","bootstrap_samples","device","threads")}
    configuration.update(feature_set=args.features, teacher=train_sup["role"],
        core_targets="unchanged archived matched, mismatched and degraded values cast to float32",
        geometry_targets=("clip(archived_matched + (mix_geometry - mix_matched)/(tau_high - tau_low), 0, 1)"
                          if args.teacher=="spatial" else "ranking only; no geometry regression"),
        mix=".50 CLS + .35 aligned grid-4x4 mean + .15 aligned native patch p20" if args.teacher=="spatial" else None,
        smooth_l1_beta=.1, rank_margins=[.20,.08,.08], dropout=.15, optimizer="AdamW",
        weight_decay=.01, cosine=True, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        selection="(archived degraded SRCC + held-out crop80 strict win - archived matched RMSE)/3")
    protocol = dict(schema=fit.SCHEMA, configuration=configuration, base=base, manifest_sha256=sha,
                    train_features=train.provenance, dev_features=dev.provenance,
                    supervision={"train":train_sup, "dev":dev_sup}, torch=str(torch.__version__), numpy=np.__version__,
                    code_sha256={f:fit.digest(fit.HERE/f) for f in ("fr_r03_content.py","compare_runs.py","fit_isolated_inputs.py",Path(__file__).name)},
                    n_train_targets=len(pairs["train"]), n_dev_targets=len(pairs["dev"]),
                    n_train_groups=len({r.group for r in pairs["train"]}), n_dev_groups=len({r.group for r in pairs["dev"]}))
    key = hashlib.sha256(fit.canonical_bytes(protocol)).hexdigest()
    if args.output.exists():
        prior = json.loads((args.output/"fit_report.json").read_bytes())
        require(prior["protocol_sha256"] == key and
                all(fit.digest(args.output/f) == s for f,s in prior["outputs_sha256"].items()),
                "Incompatible or incomplete prior fit")
        return
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".fr-spatial-") as work:
        stage = Path(work)/"run"
        stage.mkdir()
        runs = []
        for seed in args.seeds:
            head, best, trace = fit.fit_one(train, dev, args, seed)
            stats, content, joint = fit.calibrate(head, args, train, dev, rows, labels, style)
            pt = stage/f"seed-{seed}.pt"
            torch.save(dict(schema=fit.SCHEMA, styles=list(fit.STYLES), feature_names=train.names,
                       backbone_sha256=fit.KONIQ_SHA, style_checkpoint_sha256=base["checkpoint_sha256"],
                       feature_set=args.features, hidden=args.hidden, seed=seed, epoch=best["epoch"],
                       head=head.state_dict(), dev_eligible=stats["dev_eligible"], protocol_sha256=key), pt)
            restored = fit.load_frozen(pt, feature_names=dev.names, feature_backbone_sha256=fit.KONIQ_SHA,
                                       style_checkpoint_sha256=base["checkpoint_sha256"])
            with torch.inference_mode():
                c = restored(dev.x)
                j = fit.hinge(torch.as_tensor(style), c[:,:style.shape[1]], restored.anchors, restored.alphas)
            require(np.array_equal(c.numpy(), content) and np.array_equal(j.numpy(), joint), "Frozen head changed predictions")
            fit.export_predictions(stage/f"dev_predictions_seed-{seed}.csv", pairs["dev"], content, style, joint)
            metrics_path = stage/f"dev_seed-{seed}.json"
            fit.json_file(metrics_path, dict(seed=seed, best=best, metrics=stats, trace=trace))
            if seed == 20261120:
                (stage/"fr_r03_content_head.pt").write_bytes(pt.read_bytes())
            runs.append(dict(seed=seed, epoch=best["epoch"], report=metrics_path.name,
                    degraded_srcc=stats["content_against_archive"]["degraded"]["srcc"],
                    crop80=stats["content_matched_gt_control"]["crop80"]["win_rate"],
                    joint_vs_wrong=stats["joint_matched_gt_wrong"]["win_rate"],
                    style_macro_srcc=stats["joint_against_pure_style"]["macro"]["srcc"], dev_eligible=stats["dev_eligible"]))
        across = {k:{"mean":float(np.mean([r[k] for r in runs])),
                     "seed_sample_sd":float(np.std([r[k] for r in runs], ddof=1)) if len(runs)>1 else None}
                  for k in ("degraded_srcc","crop80","joint_vs_wrong","style_macro_srcc")}
        summary = dict(protocol=protocol, protocol_sha256=key, seeds=runs, summary_across_training_seeds=across,
                       frozen_seed=20261120, frozen_on="Omni development only; a priori primary seed",
                       external_validation="pending", outputs_sha256={f.name:fit.digest(f) for f in sorted(stage.iterdir())})
        fit.json_file(stage/"fit_report.json", summary)
        stage.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=fit.HERE/"train_dev.json")
    parser.add_argument("--ratings", type=Path, default=isolated.PROJECTION)
    parser.add_argument("--archive", type=Path, default=fit.ARCHIVE_ROOT)
    for name in ("train-features","dev-features","base-run","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--strength", choices=("tied","inverse-spread"), required=True)
    parser.add_argument("--features", choices=("f0","f1"), default="f1")
    parser.add_argument("--teacher", choices=("archive","spatial"), default="spatial")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261120,20261121,20261122])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.set_defaults(epochs=60, patience=8, batch_size=64, hidden=64, learning_rate=.001,
                        rank_weights=[.20,.10,.10], anchor_quantile=.5, alpha=[0.,.25,.5,1.,2.,4.,8.])
    args = parser.parse_args()
    require(args.threads >= 1 and args.bootstrap_samples >= 2 and 20261120 in args.seeds
            and len(set(args.seeds)) == len(args.seeds), "Invalid fixed seed or training budget")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
