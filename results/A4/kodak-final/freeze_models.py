"""Create a reproducible evaluation lock from completed Omni development selections."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from kodak_inputs import KONIQ_SHA, PHASE1, STYLES, digest, stable_sha

sys.path.insert(0, str(PHASE1))
from fr_r03_features import F0_NAMES, F1_NAMES
from run_phase13 import Arm, MANIFEST, SEEDS, candidate_path, check_report, parent_run
from train_style_r03 import MAIN10_SHA256


SELECTED_SEED = SEEDS[0]
PHASE = Path("results/A4/phase1-topiq-r03")
FAMILIES = {
    "f0-archive": "f0", "f1-archive": "f1", "f1-spatial": "f1", "f1-spatial-inverse": "f1",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def in_root(root, path):
    p = (root / path).resolve(strict=True)
    require(p.is_relative_to(root), f"File outside artifact root: {path}")
    return p


def rel(root, path):
    return in_root(root, path).relative_to(root).as_posix()


def parse_arm(name):
    m = re.fullmatch(r"(256|384)-(main10|aux22)-(narrow|wide|query|fresh-narrow)(?:-(invvar|noise))?", name)
    require(m is not None, f"Unrecognized Phase 1.3 arm: {name}")
    size, labels, head, weighting = m.groups()
    arm = Arm(int(size), labels == "aux22", head, weighting or "uniform")
    require(arm.name() == name, f"Noncanonical arm: {name}")
    return arm


def selected_style(root, mode, decision, runs, parents):
    name = decision["selected"]
    require(type(decision["target_met"]) is bool, f"Missing {mode} development target status")
    if name == "phase12":
        arm = None
        directory = parent_run(parents, mode, SELECTED_SEED)
    else:
        arm = parse_arm(name)
        directory = candidate_path(runs, mode, arm, SELECTED_SEED)
    directory = in_root(root, directory)
    # Reuse the selection job's original audit of gradient checks, parent hashes,
    # actual updates, protocol, predictions and complete FR reference tiers.
    report = check_report(directory, mode, SELECTED_SEED, arm)
    checkpoint = directory / "best.pt"
    p = read(directory/"protocol.json")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    require(p == saved["protocol"] == report["protocol"] and saved["selection"] == report["selection"]
            and isinstance(saved["model"], dict) and bool(saved["model"]), f"{mode} checkpoint metadata differs")
    require(p["mode"] == report["mode"] == mode and p["seed"] == report["seed"] == SELECTED_SEED
            and p["styles"] == list(STYLES) and p["input_sha256"] == MANIFEST
            and p["main10_sha256"] == MAIN10_SHA256 and p["official_sha256"]["koniq"] == KONIQ_SHA,
            f"Wrong {mode} protocol, label set or canonical encoder")
    entry = dict(path=rel(root, checkpoint), sha256=report["checkpoint_sha256"], configuration=name,
                 seed=SELECTED_SEED, phase13_target_met=decision["target_met"],
                 protocol_path=rel(root, directory/"protocol.json"), protocol_sha256=digest(directory/"protocol.json"),
                 dev_report_path=rel(root, directory/"dev_report.json"), dev_report_sha256=digest(directory/"dev_report.json"),
                 dev_predictions_sha256=report["dev_predictions_sha256"])
    if mode == "fr":
        entry["dev_three_tier_sha256"] = report["dev_reference_tiers"]["csv_sha256"]
    return entry


def final_head(root, receipt_path, receipt):
    from select_content_refinement import CORE_FREEZE, CORE_PAIRED, DRAWS, EXTENSION, decide
    stage = receipt["final_selection"]
    local = receipt_path.parent
    def bound(entry):
        p = in_root(root,local/entry["path"])
        require(digest(p)==entry["sha256"],f"Final selection evidence changed: {p.name}")
        return p
    original = bound(stage["original_receipt"])
    report = read(bound(stage["report"]))
    require(digest(original)==CORE_FREEZE and report["core_receipt"]==stage["original_receipt"]
            and digest(bound(report["core_comparison"]))==CORE_PAIRED
            and report["schema"]=="a4-fr-final-refinement-comparison-v1" and report["style_base"]==receipt["style_base"]
            and report["dev_images"]==429 and report["source_groups"]==267 and report["samples"]==DRAWS
            and report["training_seeds"]==list(SEEDS) and report["bootstrap_seed"]==SELECTED_SEED,
            "Final selection does not bind the original Omni comparison and paired resampling")
    chosen,status,rule,criteria = decide(report["absolute"])
    require(chosen==receipt["selected_configuration"]==report["selected_configuration"]
            and status==receipt["status"]==report["status"] and rule==stage["rule"]==report["decision_rule"]
            and criteria==report["criteria"],"Final selection does not reproduce its prescribed development rule")
    candidates = {name:original.parent/name for name in FAMILIES}
    candidates[EXTENSION]=original.parent.parent/"rank-refinement"/EXTENSION
    require(candidates.keys()==report["fit_reports"].keys(),"Missing one of the five fit reports")
    for name,directory in candidates.items():
        require(bound(report["fit_reports"][name])==directory/"fit_report.json","Wrong final candidate fit evidence")
    return candidates[chosen]/"fr_r03_content_head.pt"


def select_content(root, receipt_path, receipt, fr, selection_sha):
    base = receipt["style_base"]
    require(receipt["schema"] == "style-topiq-fr-content-freeze-1" and
            receipt["status"] in ("development_pass", "development_gate_failed")
            and receipt["decision_data"] == "Omni train/dev only" and receipt["manifest_sha256"] == MANIFEST,
            "Expected the frozen Phase 1.4 Omni development decision")
    require(receipt["head_seed"] == base["seed"] == SELECTED_SEED and
            base["configuration"] == fr["configuration"] and base["reference_rank_weight"] == .05
            and base["phase13_selection_sha256"] == selection_sha and
            base["checkpoint_sha256"] == fr["sha256"] and
            all(base[k] == fr[k] for k in ("protocol_sha256","dev_report_sha256","dev_predictions_sha256",
                                           "dev_three_tier_sha256")), "Phase 1.4 was fitted to a different FR style base")
    source = in_root(root, receipt_path.parent/receipt["style_checkpoint_path"])
    require(rel(root, source) == fr["path"], "Style checkpoint path differs from the selected arm")
    family = receipt["selected_configuration"]
    if "final_selection" in receipt:
        expected_head=final_head(root,receipt_path,receipt)
    else:
        require(family in FAMILIES, "Unknown content-head family")
        expected_head=receipt_path.parent/family/"fr_r03_content_head.pt"
    head_path = in_root(root, receipt_path.parent/receipt["head_path"])
    require(head_path == in_root(root, expected_head)
            and digest(head_path) == receipt["head_sha256"], "Content-head file or SHA differs from its selection")
    state = torch.load(head_path, weights_only=True, map_location="cpu")
    feature_set = FAMILIES.get(family,receipt["feature_set"])
    require(feature_set in ("f0","f1"),"Unknown final content feature family")
    feature_names = list(F0_NAMES if feature_set == "f0" else F1_NAMES)
    require(state["schema"] == "fr-r03-content-1" and state["seed"] == SELECTED_SEED and
            state["styles"] == list(STYLES) and state["style_checkpoint_sha256"] == fr["sha256"] and
            state["feature_set"] == receipt["feature_set"] == feature_set and
            state["feature_names"] == receipt["feature_names"] == feature_names and
            state["backbone_sha256"] == receipt["feature_backbone_sha256"] == KONIQ_SHA,
            "Content-head metadata differs from the frozen feature order, backbone or fitted FR checkpoint")
    from fr_r03_content import ContentHead
    verifier = ContentHead(len(feature_names),state["hidden"])
    verifier.load_state_dict(state["head"],strict=True)
    require(all(torch.isfinite(v).all().item() for v in verifier.state_dict().values()) and
            (verifier.scale > 0).all().item(), "Frozen content state contains invalid weights or feature scales")
    coefficients = receipt["coefficients"]
    require(coefficients["style_order"] == list(STYLES) and stable_sha(coefficients) == receipt["coefficients_sha256"],
            "Frozen coefficient dictionary SHA or profile order differs")
    for tensor, key in (("anchors","tau"),("alphas","alpha")):
        actual = state["head"][tensor].detach().to(dtype=torch.float32).numpy().astype("<f4",copy=False)
        expected = np.asarray(coefficients[key], dtype="<f4")
        require(actual.shape == (10,) and np.isfinite(actual).all() and
                np.array_equal(actual,expected) and hashlib.sha256(actual.tobytes()).hexdigest() == receipt[tensor+"_sha256"],
                f"Frozen {tensor} disagree with the content head")
    trained = head_path.parent / "fit_report.json"
    fit = read(trained)
    seed_file = f"seed-{SELECTED_SEED}.pt"
    require(fit["frozen_seed"] == SELECTED_SEED and
            fit["outputs_sha256"]["fr_r03_content_head.pt"] == fit["outputs_sha256"][seed_file] == receipt["head_sha256"]
            and digest(in_root(root,head_path.parent/seed_file)) == receipt["head_sha256"]
            and fit["protocol_sha256"] == state["protocol_sha256"], "Head differs from the original primary-seed fit report")
    return dict(path=rel(root,head_path),sha256=receipt["head_sha256"],configuration=family,seed=SELECTED_SEED,
                selection_receipt_path=rel(root,receipt_path),selection_receipt_sha256=digest(receipt_path),
                fit_report_path=rel(root,trained),fit_report_sha256=digest(trained),
                selection_status=receipt["status"],feature_set=feature_set, feature_backbone_sha256=KONIQ_SHA,
                coefficients_sha256=receipt["coefficients_sha256"],anchors_sha256=receipt["anchors_sha256"],
                alphas_sha256=receipt["alphas_sha256"])


def freeze(args):
    root = args.artifact_root.resolve(strict=True)
    status_path = in_root(root, args.phase13_status)
    status = read(status_path)
    require(status.get("status") == "complete" and set(status["decisions"]) == {"nr", "fr"},
            "Phase 1.3 must have final NR and FR decisions before locking Kodak evaluation")
    fr_decision = status["decisions"]["fr"]
    if args.fr_status:
        consumed = in_root(root,args.fr_status)
        other = read(consumed)
        require(other.get("status") == "complete" and other["decisions"]["fr"] == fr_decision,
                "The separate FR selection differs from the combined final Phase 1.3 decision")
    else:
        consumed = status_path
    receipt_file = in_root(root,args.content_freeze)
    model = {mode:selected_style(root,mode,status["decisions"][mode],root/args.phase13_runs,root/args.parents)
             for mode in ("nr","fr")}
    receipt = read(receipt_file)
    model["content"] = select_content(root,receipt_file,receipt,model["fr"],digest(consumed))
    return dict(schema="a4-evaluation-freeze-v1",status="locked",styles=list(STYLES),seed=SELECTED_SEED,
                decision_data="Omni train/dev only",koniq_sha256=KONIQ_SHA,**model,
                phase13_status_path=rel(root,status_path),phase13_status_sha256=digest(status_path),
                phase13_status_used_by_content_path=rel(root,consumed),phase13_status_used_by_content_sha256=digest(consumed),
                generator_sha256=digest(Path(__file__)))


def install(path, value):
    data = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    try:
        try:
            os.link(temp,path)
        except FileExistsError:
            require(path.is_file() and path.read_bytes()==data, "A different existing freeze file cannot be replaced")
    finally:
        temp.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root", type=Path, required=True, help="Published repository/evaluation bundle root")
    p.add_argument("--phase13-status",type=Path,default=PHASE/"phase13/runs/phase13_status_both.json")
    p.add_argument("--fr-status",type=Path,help="Separate completed FR decision consumed by 1.4, if applicable")
    p.add_argument("--phase13-runs",type=Path,default=PHASE/"phase13/runs")
    p.add_argument("--parents",type=Path,default=PHASE/"runs")
    p.add_argument("--content-freeze",type=Path,default=PHASE/"phase14/final/fr_content_freeze.json")
    p.add_argument("--output",type=Path,default=Path("results/A4/kodak-final/r03_frozen.json"))
    a=p.parse_args()
    value=freeze(a)
    out=a.artifact_root/a.output
    print(f"{install(out,value)}  {out.name}")


if __name__=="__main__":
    main()
