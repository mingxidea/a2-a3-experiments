"""Frozen Kodak24 input map. This module loads no preference models."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

PHASE0 = Path(__file__).resolve().parents[1] / "phase0-audit"
PHASE1 = PHASE0.parent / "phase1-topiq-r03"
sys.path.insert(0, str(PHASE0))
from fill_official_topiq import POINTS, POINTS_SHA, checked, digest
from shortcut_audit import OLD, PAIRED_SHA, RATES, SCORES_SHA, SOURCES, STYLES, grid, read_csv

SPATIAL_SHA = "8645288af79b5409ecb48f8335f59b493df9c7b9289303e61cc0b043e5081b51"
CROP_SHA = "68014fb0edebe25afa75f1062d8abdd813aace093541aeae7957e33afd680306"
CONDITIONS = ("intact", "crop80", "crop50", "mismatched")
KONIQ_SHA = "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c"


def read_checked_json(path, expected):
    return json.loads(checked(path, expected).read_bytes())


def stable_sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def existing(root, name):
    target = (root / name).resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"Missing file or path outside asset root: {name}")
    return target


@dataclass
class InputSet:
    rows: list
    targets: dict
    refs: dict
    ref_shas: dict
    receipt: dict


def verify_inputs(args):
    rows = grid(read_csv(args.inventory, SCORES_SHA))
    historical = read_csv(args.repo / POINTS, POINTS_SHA)
    old = {f"{r['source']}-{r['tag']}/{r['style']}": r for r in historical}
    if len(old) != 960:
        raise ValueError("Incomplete historical rate inventory")
    if getattr(args, "unified_assets", None):
        unified = args.unified_assets.resolve(strict=True)
        old_root = new_root = unified
    else:
        unified = None
        old_root = (args.old_assets or args.repo).resolve(strict=True)
        new_root = args.new_assets.resolve(strict=True)
    refs, ref_shas, targets = {}, {}, {}
    for r in rows:
        key, source = r["id"], r["source"]
        if key != f"{source}-{r['tag']}/{r['style']}" or ref_shas.setdefault(source, r["reference_sha256"]) != r["reference_sha256"]:
            raise ValueError(f"Source/style or reference differs: {key}")
        if r["tag"] in OLD:
            o = old[key]
            if any(r[k] != o[k] for k in ("image_sha256", "reference_sha256")):
                raise ValueError(f"Published old-rate digests differ: {key}")
            path = existing(old_root, o["image"]) if unified is None else existing(unified, f"targets/{key}.png")
        else:
            path = existing(new_root, r["image"]) if unified is None else existing(unified, f"targets/{key}.png")
            if source not in refs:
                p = existing(new_root, r["reference"]) if unified is None else existing(unified, f"references/{source}.png")
                refs[source] = checked(p, r["reference_sha256"])
        targets[key] = checked(path, r["image_sha256"])
    if (len(targets) != len({r["image_sha256"] for r in rows}) or len(refs) != len(set(ref_shas.values())) or
            set(refs) != set(SOURCES) or Counter(r["tag"] for r in rows) != {t:240 for t in RATES}):
        raise ValueError("Incomplete or duplicate input grid")
    spatial = grid(read_csv(args.spatial, SPATIAL_SHA))
    for a, b in zip(rows, spatial, strict=True):
        if any(a[k] != b[k] for k in ("id", "source", "style", "tag", "image_sha256", "reference_sha256")):
            raise ValueError("DINO spatial controls use different source bytes")
    receipt = dict(schema=1, inputs=1920, unique_references=len(refs), rates=list(RATES), styles=list(STYLES),
                   eight_rate_sha256=SCORES_SHA, old_roster_sha256=POINTS_SHA, spatial_sha256=SPATIAL_SHA,
                   manifest_identity=stable_sha([[r[k] for k in ("id","image_sha256","reference_sha256")] for r in rows]),
                   original_refs=dict(sorted(ref_shas.items())))
    return InputSet(rows, targets, refs, ref_shas, receipt)


def source_next(source):
    return SOURCES[(SOURCES.index(source) + 1) % len(SOURCES)]
