"""Exercise both freeze routes with real published style runs and a disposable synthetic head.

Run this file directly with --artifact-root /path/to/repository. No image data is used.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import freeze_models as fm
from fr_r03_content import ContentHead
from kodak_models import lock_files


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def copy_evidence(source, target, mode):
    files = ["best.pt", "protocol.json", "dev_report.json", "dev_predictions.csv", "gradient_smoke.json",
             "dev_trace.json"]
    if mode == "fr":
        files.append("dev_reference_tiers.csv")
    target.mkdir(parents=True)
    for name in files:
        src, dst = source/name, target/name
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)


def exercise(source_root, fallback):
    seed, phase, styles = fm.SELECTED_SEED, fm.PHASE, list(fm.STYLES)
    chosen = "phase12" if fallback else fm.Arm().name()
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        args = SimpleNamespace(artifact_root=root, phase13_runs=phase/"phase13/runs", parents=phase/"runs",
                               phase13_status=phase/"phase13/runs/phase13_status_both.json", fr_status=None,
                               content_freeze=phase/"phase14/fit/fr_content_freeze.json")
        for mode in ("nr","fr"):
            if fallback:
                where = fm.parent_run(args.parents, mode, seed)
            else:
                where = fm.candidate_path(args.phase13_runs, mode, fm.parse_arm(chosen), seed)
            copy_evidence(source_root/where, root/where, mode)
        status = root/args.phase13_status
        rank = {"selected": chosen, "target_met": False}
        dump(status, {"status": "running", "decisions": {"nr": rank, "fr": rank}})
        test = unittest.TestCase()
        with test.assertRaisesRegex(ValueError, "final NR and FR"):
            fm.freeze(args)
        dump(status, {"status": "complete", "decisions": {"nr": rank, "fr": rank}})
        consumed = status
        if fallback:
            args.fr_status = args.phase13_runs/"phase13_status_fr.json"
            consumed = root/args.fr_status
            dump(consumed, {"status":"complete", "decisions":{"fr":rank}})
        receipt_path = root/args.content_freeze
        base_run = root/where  # The loop ends with the selected FR run.
        dev = fm.read(base_run/"dev_report.json")
        base = dict(configuration=chosen, seed=seed, reference_rank_weight=.05,
                    phase13_selection_sha256=fm.digest(consumed), checkpoint_sha256=dev["checkpoint_sha256"],
                    protocol_sha256=fm.digest(base_run/"protocol.json"), dev_report_sha256=fm.digest(base_run/"dev_report.json"),
                    dev_predictions_sha256=dev["dev_predictions_sha256"], dev_three_tier_sha256=dev["dev_reference_tiers"]["csv_sha256"])
        torch.manual_seed(seed)
        names = list(fm.F1_NAMES)
        head = ContentHead(len(names),8)
        head.anchors.copy_(torch.linspace(.1,.9,10))
        head.alphas.fill_(.5)
        coef = dict(style_order=styles,tau=head.anchors.tolist(),alpha=head.alphas.tolist())
        head_file = receipt_path.parent/"f1-spatial/fr_r03_content_head.pt"
        head_file.parent.mkdir(parents=True)
        fit_key = hashlib.sha256(b"public synthetic lock-generator test").hexdigest()
        torch.save(dict(schema="fr-r03-content-1",seed=seed,styles=styles,style_checkpoint_sha256=base["checkpoint_sha256"],
                        feature_set="f1",feature_names=names,backbone_sha256=fm.KONIQ_SHA,head=head.state_dict(),
                        hidden=8,dev_eligible=False,protocol_sha256=fit_key),head_file)
        seed_file = head_file.with_name(f"seed-{seed}.pt")
        shutil.copyfile(head_file,seed_file)
        digest = fm.digest(head_file)
        dump(head_file.with_name("fit_report.json"),dict(frozen_seed=seed,protocol_sha256=fit_key,
             outputs_sha256={head_file.name:digest,seed_file.name:digest}))
        receipt = dict(schema="style-topiq-fr-content-freeze-1",status="development_gate_failed",decision_data="Omni train/dev only",
                       manifest_sha256=fm.MANIFEST,head_seed=seed,style_base=base,
                       style_checkpoint_path=os.path.relpath(base_run/"best.pt",receipt_path.parent),selected_configuration="f1-spatial",
                       head_path="f1-spatial/fr_r03_content_head.pt",head_sha256=digest,feature_set="f1",feature_names=names,
                       feature_backbone_sha256=fm.KONIQ_SHA,coefficients=coef,coefficients_sha256=fm.stable_sha(coef),
                       anchors_sha256=hashlib.sha256(np.array(coef["tau"],dtype="<f4").tobytes()).hexdigest(),
                       alphas_sha256=hashlib.sha256(np.array(coef["alpha"],dtype="<f4").tobytes()).hexdigest())
        dump(receipt_path,receipt)
        if fallback:
            dump(consumed, {"status":"complete","decisions":{"fr":{"selected":"256-main10-wide","target_met":False}}})
            with test.assertRaisesRegex(ValueError, "separate FR selection differs"):
                fm.freeze(args)
            dump(consumed, {"status":"complete","decisions":{"fr":rank}})
        value = fm.freeze(args)
        test.assertEqual(value["fr"]["path"], (where/"best.pt").as_posix())
        test.assertEqual(value["content"]["selection_status"],"development_gate_failed")
        freeze_path = root/"test-only/frozen.json"
        out_sha = fm.install(freeze_path,value)
        test.assertEqual(out_sha, fm.install(freeze_path,fm.freeze(args)))
        lock, _, _ = lock_files(SimpleNamespace(freeze=freeze_path,freeze_sha256=out_sha,artifact_root=root))
        test.assertEqual(lock,value)
        with test.assertRaisesRegex(ValueError,"cannot be replaced"):
            fm.install(freeze_path,dict(value,seed=seed+1))
        for key, bad in [("head_seed",seed+1),("head_sha256","0"*64),("alphas_sha256","0"*64)]:
            with test.subTest(key=key), test.assertRaises(ValueError):
                fm.select_content(root,receipt_path,dict(receipt,**{key:bad}),value["fr"],fm.digest(consumed))
        print(f"OK {chosen}: real NR/FR checkpoint evidence; synthetic head; no images")


def refinement_rule():
    from select_content_refinement import EXTENSION, KEYS, SCOPES, decide
    core = {name:{scope:dict(zip(KEYS,({"mean":v} for v in (.20,.94,.84,-.001)),strict=True))
                  for scope in SCOPES} for name in fm.FAMILIES}
    def check(primary, mean, expected):
        extra={scope:{k:{"mean":v} for k,v in zip(KEYS,scores,strict=True)}
               for scope,scores in zip(SCOPES,(primary,mean),strict=True)}
        assert decide({**core,EXTENSION:extra})[:3]==expected
    formal=(.46,.88,.91,-.001)
    experimental=(.25,.92,.85,-.001)
    failed=("f0-archive","development_gate_failed","original_core_selection")
    check(formal,formal,(EXTENSION,"development_pass","formal_targets"))
    check(experimental,experimental,(EXTENSION,"development_gate_failed","experimental_improvement"))
    check(formal,experimental,failed)
    check((None,.95,.91,-.001),experimental,failed)
    check((.25,.95,.82,-.001),experimental,failed)
    print("OK final decision: both scopes jointly satisfy a single rule; undefined or regressed scores fail")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root", type=Path, required=True)
    root = p.parse_args().artifact_root.resolve(strict=True)
    for fallback in (False, True):
        exercise(root, fallback)
    refinement_rule()
