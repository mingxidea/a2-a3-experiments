"""FP32 inference for the sealed NR, FR style and spatial content checkpoints."""

from collections import defaultdict
import hashlib
import io
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

from kodak_inputs import KONIQ_SHA, PHASE1, STYLES, checked, read_checked_json, stable_sha


def lock_files(args):
    lock = read_checked_json(args.freeze, args.freeze_sha256)
    if (lock.get("schema") != "a4-evaluation-freeze-v1" or lock.get("status") != "locked"
            or lock.get("styles") != list(STYLES) or lock.get("koniq_sha256") != KONIQ_SHA):
        raise ValueError("Expected locked ten-profile evaluation manifest and pinned KonIQ encoder")
    root = (args.artifact_root or args.freeze.parent).resolve(strict=True)
    assets = {}
    for kind in ("nr", "fr", "content"):
        entry = lock[kind]
        path = (root / entry["path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"{kind} escapes the artifact root")
        assets[kind] = checked(path, entry["sha256"])
    head_lock = lock["content"]
    receipt = (root / head_lock["selection_receipt_path"]).resolve(strict=True)
    if not receipt.is_relative_to(root):
        raise ValueError("Content selection receipt escapes the artifact root")
    selection = read_checked_json(receipt, head_lock["selection_receipt_sha256"])
    if (selection["head_sha256"] != head_lock["sha256"]
            or selection["style_base"]["checkpoint_sha256"] != lock["fr"]["sha256"]
            or selection["feature_backbone_sha256"] != KONIQ_SHA):
        raise ValueError("Content selection receipt does not bind these frozen model files")
    return lock, assets, selection


def style_model(repo, path, expected, mode, device):
    import r03_model
    import train_style_r03 as core
    import train_style_ablation as ablation
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    p = ckpt["protocol"]
    if p.get("mode") != mode or p.get("main10_sha256") != core.MAIN10_SHA256 or p.get("styles") != list(STYLES):
        raise ValueError(f"Expected SHA-bound R03 {mode} checkpoint with the official ten profiles")
    if "ablation" in p:
        del ckpt
        model, p = ablation.load_selected(repo, path, expected, device=device)
        geometry = p["ablation"]["resize_mode"]
        size = p["ablation"]["size"]
    else:
        model, _ = r03_model.make_model(repo, mode, p["variant"], p["gate_init"], p["seed"])
        model.load_state_dict(ckpt["model"], strict=True)
        model.to(device)
        geometry, size = "square", p["size"]
    if size not in (256, 384) or geometry not in ("square","short-side"):
        raise ValueError("Unexpected locked style model geometry")
    return model.requires_grad_(False).eval(), (size, geometry)


def load_models(args, lock, paths, selection):
    repo = args.model_repo.resolve(strict=True)
    sys.path[:0] = [str(PHASE1), str(repo), str(repo / "fr-r02"), str(repo / "style-topiq-r01-training")]
    import train_style_r03 as core
    core.load_libraries(repo)
    from r03_model import checked_weight
    from preference_model.omni22.topiq import load_network
    from fr_r03_features import F0_NAMES, F1_NAMES
    from fr_r03_content import load_frozen
    if args.weight_dir:
        os.environ["A4_TOPIQ_WEIGHTS"] = str(args.weight_dir.resolve(strict=True))
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.device(args.device).type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Requested CUDA device unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    models = {m:style_model(repo, paths[m], lock[m]["sha256"], m, args.device) for m in ("nr","fr")}
    saved = torch.load(paths["content"], weights_only=True, map_location="cpu")
    kind = saved["feature_set"]
    names = {"f0":F0_NAMES,"f1":F1_NAMES}[kind]
    if selection["feature_set"] != kind or selection["feature_names"] != list(names):
        raise ValueError("Content selection receipt uses different ordered pair features")
    head = load_frozen(paths["content"], feature_names=names, feature_backbone_sha256=KONIQ_SHA,
                       style_checkpoint_sha256=lock["fr"]["sha256"], device=args.device).requires_grad_(False)
    koniq = load_network(weights=checked_weight(repo, "koniq")).requires_grad_(False).eval().to(args.device)
    calibration = {k: getattr(head, k).detach().cpu().tolist() for k in ("anchors","alphas")}
    if (not np.isfinite(calibration["anchors"]).all() or not np.isfinite(calibration["alphas"]).all()
            or min(calibration["anchors"]) < 0 or max(calibration["anchors"]) > 1 or min(calibration["alphas"]) < 0):
        raise ValueError("Frozen content calibration is invalid")
    coefficients = selection["coefficients"]
    if coefficients["style_order"] != list(STYLES) or stable_sha(coefficients) != selection["coefficients_sha256"]:
        raise ValueError("Content coefficient ordering or canonical receipt SHA differs")
    for name, key in (("anchors","tau"),("alphas","alpha")):
        actual = np.asarray(calibration[name],dtype="<f4")
        recorded = np.asarray(coefficients[key],dtype="<f4")
        if (not np.array_equal(actual,recorded) or
                hashlib.sha256(actual.tobytes()).hexdigest() != selection[name+"_sha256"]):
            raise ValueError("Frozen content coefficient bytes differ from selection receipt: "+name)
    return models, koniq, head, kind, dict(**calibration, feature_names=names, feature_kind=kind,
                                          feature_backbone_sha256=saved["backbone_sha256"],
                                          style_base_sha256=saved["style_checkpoint_sha256"],
                                          content_protocol_sha256=saved["protocol_sha256"],
                                          dev_eligible=bool(saved["dev_eligible"]), training_seed=saved["seed"],
                                          selection_status=selection["status"],
                                          calibration_sha256=stable_sha(calibration))


def read_rgb(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"PNG changed after initial verification: {path}")
    with Image.open(io.BytesIO(data)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def stack_content(images, device):
    return torch.from_numpy(np.stack([np.asarray(im.resize((256, 256), Image.Resampling.BICUBIC),
                                                dtype=np.uint8) for im in images])).permute(0,3,1,2).to(
        device=device, dtype=torch.float32).div_(255.)


def style_scores(model_spec, targets, refs, device):
    from train_style_ablation import target_frame, image_in_frame
    model, (size, geometry) = model_spec
    grouped = defaultdict(list)
    for i, target in enumerate(targets):
        grouped[target_frame(target, size, geometry)].append(i)
    output = torch.empty(len(targets), len(STYLES), device=device)
    for frame, indices in grouped.items():
        arrays = [targets] + ([refs] if refs is not None else [])
        inputs = [torch.stack([image_in_frame(images[i], frame, geometry, (False, None)) for i in indices])
                  .to(device=device,dtype=torch.float32).div_(255.) for images in arrays]
        value = model.forward_cross_attention(*inputs).float().sigmoid()
        if value.shape != (len(indices), len(STYLES)):
            raise ValueError("Frozen style checkpoint did not return exactly 10 evaluation profiles")
        output[indices] = value
    return output


@torch.inference_mode()
def score_batch(models, koniq, head, kind, originals, ref, wrong_ref, device):
    from fr_content import encode_images, pair_features as pair_f0
    from fr_r03_features import pair_features
    from fr_r03_content import score_axes
    from fr_target_crop import center_crop
    result = {}
    references = [ref]*len(originals)
    wrong_refs = [wrong_ref]*len(originals)
    ref_pyramid = encode_images(koniq, stack_content([ref, wrong_ref], device))
    target_feature, nr_intact = None, None
    for condition in ("intact","crop80","crop50","mismatched"):
        if condition.startswith("crop"):
            targets = [center_crop(im, int(condition[4:])) for im in originals]
        else:
            targets = originals
        mismatch = condition == "mismatched"
        if mismatch:
            feat, nr = target_feature, nr_intact
        else:
            feat = encode_images(koniq, stack_content(targets, device))
            nr = style_scores(models["nr"], targets, None, device)
            if condition == "intact":
                target_feature, nr_intact = feat, nr
        reference = [x[int(mismatch):int(mismatch)+1].expand(len(targets),-1,-1,-1) for x in ref_pyramid]
        x = pair_f0(feat, reference) if kind == "f0" else pair_features(feat, reference, pair_f0)[1]
        fr = style_scores(models["fr"], targets, wrong_refs if mismatch else references, device)
        values = score_axes(head, x, fr, with_joint=True)
        joint = values["joint_score"]
        if (joint > fr + 1e-6).any():
            raise ValueError("Frozen unilateral adjustment increased a score")
        out = torch.cat([nr, values["style_score"], joint, values["content_score"][:,None]], dim=1)
        if out.shape != (len(targets),31) or not torch.isfinite(out).all() or (out < 0).any() or (out > 1).any():
            raise ValueError("Invalid score array")
        result[condition] = out.cpu().numpy()
    return result
