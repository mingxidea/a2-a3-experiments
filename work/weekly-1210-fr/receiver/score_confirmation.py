"""Score and test the fixed three-source A7 confirmation panel locally."""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile

from score_queue import already_scored, ready

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REPO = WORK.parents[1]
ARCHIVE = REPO / "results/A7/metrics-and-complexity/kodak24_12rate_complete_all_metrics.csv"
PILOT_SCORES = WORK / "upstream/stage1_pilot/S0_baseline/scores.csv"
PILOT_BACKEND = WORK / "scores/Early_content_only/scores.receipt.json"
DATA = WORK / "download/confirmation"
OUT = REPO / "results/weekly-1210-fr/confirmation"
SCHEMES = ("Early_content_only", "S1_quarter_amplitude")
SOURCES = ("kodim04", "kodim09", "kodim18")
ANCHORS = ("kodim03", "kodim13", "kodim23")
S0 = "S0_baseline"
R03 = "nr_r03_target_style_score"
TOLERANCE = 0.02
sys.path.insert(0, str(WORK / "upstream/evaluation"))
import pilot

pilot.SOURCES = SOURCES
pilot.KEYS = tuple(product(SOURCES, pilot.STYLES, pilot.RATES))
KEYS = pilot.KEYS
WIRE = ("input_sha256", "first_use_sha256", "theta_sha256", "content_frame_sha256", "style_sha256")
FROZEN_FIELDS = tuple(pilot.FR) + tuple(pilot.LIMITS)


def ensure(condition, problem):
    if not condition:
        raise ValueError(problem)


def ident(row):
    return tuple(row[field] for field in ("source", "style", "tag"))


def number_matches(a, b):
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)


def frozen_scale(archive_rows):
    anchor_keys = set(product(ANCHORS, pilot.STYLES, pilot.RATES))
    archived = {ident(row): row for row in archive_rows if ident(row) in anchor_keys}
    anchors = pilot.read(PILOT_SCORES)
    ensure(len(archived) == len(anchors) == len(anchor_keys) == 60, "Incomplete calibration anchors")
    bounds = {field: 0.0 for field in FROZEN_FIELDS}
    for anchor in anchors:
        row = archived[ident(anchor)]
        for key in ("image_sha256", "reference_sha256"):
            ensure(anchor[key] == row[key], ("Calibration hash", ident(anchor), key))
        for field in bounds:
            bounds[field] = max(bounds[field], abs(pilot.number(row, field) - pilot.number(anchor, field)))
    ensure(bounds[R03] < 1e-5, "Archived R03 score differs from frozen pilot scale")
    return dict(anchors=len(anchors), source_ids=ANCHORS, max_absolute_difference=bounds,
                pilot_s0_scores_sha256=pilot.sha(PILOT_SCORES))


def materialized(manifest, scheme, archive):
    rows = pilot.panel(pilot.read(manifest))
    audited = {}
    references = REPO / "experiments/kodak_style_routes/full24/input/sources"
    reference_hashes = {source: pilot.sha(references / (source + ".png")) for source in SOURCES}
    for key, row in rows.items():
        source, style, tag = key
        ensure(row["scheme"] == scheme, ("Manifest scheme", key))
        image_rel = PurePosixPath(row["image"]).parts[-2:]
        ensure(image_rel == (f"{source}-{tag}", f"{style}.png"), ("Image relative identity", key, image_rel))
        image = manifest.parent.joinpath(*image_rel)
        receipt_path = image.with_suffix(".json")
        receipt = json.loads(receipt_path.read_bytes())
        ensure(ident(receipt) == key and receipt["scheme"] == scheme, ("Receipt identity", key))
        image_sha = pilot.sha(image)
        ensure(image_sha == receipt["output_sha256"], ("Output image hash", key))
        pin = archive[key]
        ensure(reference_hashes[source] == pin["reference_sha256"], ("Reference hash", key))
        if receipt.get("reference_sha256"):
            ensure(receipt["reference_sha256"] == pin["reference_sha256"], ("Receipt reference hash", key))
        if scheme == S0:
            ensure(pin["image_sha256"] == image_sha, ("S0 differs from archived image", key))
        ensure(receipt["max_abs_error"] == 0, ("Packet reconstruction error", key))
        for prefix in ("installed", "first_use"):
            field = prefix + "_bpp"
            derived = receipt[prefix + "_bytes"] * 8 / 393216
            ensure(all(number_matches(derived, item[field]) for item in (row, pin, receipt)),
                   ("Wire bpp mismatch", key, prefix))
        audited[key] = dict(image_sha256=image_sha, receipt_sha256=pilot.sha(receipt_path),
                            reference_sha256=reference_hashes[source],
                            installed_bpp=pin["installed_bpp"], first_use_bpp=pin["first_use_bpp"],
                            **{field: receipt[field] for field in WIRE})
    return audited


def compare_packets(baseline, candidate):
    for key in KEYS:
        for field in WIRE:
            ensure(baseline[key][field] == candidate[key][field], ("Different receiver packet input", key, field))


def validate_score(path, manifest, inventory):
    receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
    ensure(receipt["scores_sha256"] == pilot.sha(path)
           and receipt["manifest_sha256"] == pilot.sha(manifest)
           and receipt["frozen"] and receipt["rows"] == len(inventory), "Candidate scoring receipt mismatch")
    pinned = json.loads(PILOT_BACKEND.read_bytes())
    ensure(receipt["evalbundle"] == pinned["evalbundle"], "Candidate scoring bundle differs from pilot")
    scores = pilot.panel(pilot.read(path), FROZEN_FIELDS)
    for key, row in scores.items():
        audited = inventory[key]
        for field in ("image_sha256", "reference_sha256", *WIRE):
            ensure(row[field] == str(audited[field]), ("Score audit mismatch", key, field))
        for field in ("installed_bpp", "first_use_bpp"):
            ensure(number_matches(row[field], audited[field]), ("Score rate mismatch", key, field))
        style = key[1]
        ensure(number_matches(row[R03], row[f"nr_r03_prediction_{style}"]), ("Target R03 head mismatch", key))
    return scores, receipt


def publish(path, contents):
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        draft = Path(stream.name)
        if path.suffix == ".csv":
            writer = csv.DictWriter(stream, fieldnames=list(contents[0]))
            writer.writeheader()
            writer.writerows(contents)
        else:
            json.dump(contents, stream, indent=2, allow_nan=False)
            stream.write("\n")
    try:
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)

def snapshot(table, baseline_profile):
    profile, conflict = pilot.profile(table)
    return dict(**pilot.compare(profile, baseline_profile), source_profiles=profile, conflict=conflict)


def evaluate(scheme, manifest, baseline_manifest, archive, inventory, baseline_inventory, scale, output):
    scored = output / "scores.csv"
    scores, receipt = validate_score(scored, manifest, inventory)
    selected = {}
    points = []
    for key in KEYS:
        a, b = archive[key], scores[key]
        keep = pilot.number(b, R03) >= pilot.number(a, R03) - TOLERANCE
        picked = b if keep else a
        selected[key] = picked
        points.append(dict(source=key[0], style=key[1], tag=key[2],
                           selection=scheme if keep else S0, reference_sha256=a["reference_sha256"],
                           installed_bpp=a["installed_bpp"], first_use_bpp=a["first_use_bpp"],
                           s0_image_sha256=a["image_sha256"], candidate_image_sha256=b["image_sha256"],
                           selected_image_sha256=picked["image_sha256"],
                           s0_receipt_sha256=baseline_inventory[key]["receipt_sha256"],
                           candidate_receipt_sha256=inventory[key]["receipt_sha256"],
                           **{f"{prefix}_{m}": row[m] for prefix, row in
                              (("s0", a), ("candidate", b), ("selected", picked)) for m in FROZEN_FIELDS}))
    baseline = pilot.profile(archive)[0]
    archive_snapshot = snapshot(archive, baseline)
    result = dict(scheme=scheme, distinct_sources=list(SOURCES), rows=60, fallback_r03_tolerance=TOLERANCE,
                  baseline_archive_sha256=pilot.sha(ARCHIVE), baseline_manifest_sha256=pilot.sha(baseline_manifest),
                  candidate_manifest_sha256=pilot.sha(manifest), candidate_scores_sha256=pilot.sha(scored),
                  evaluation_bundle=receipt["evalbundle"], pilot_archive_scale_check=scale,
                  baseline=archive_snapshot, candidate_only=snapshot(scores, baseline),
                  receiver_fallback=snapshot(selected, baseline),
                  fallbacks=sum(r["selection"] == S0 for r in points),
                  fallback_counts_by_source={s: sum(r["source"] == s and r["selection"] == S0 for r in points)
                                             for s in SOURCES})
    publish(output / "paired_selection.csv", points)
    publish(output / "results.json", result)
    print(f"Finished {scheme}: raw gate={result['candidate_only']['passed']}, "
          f"fallback gate={result['receiver_fallback']['passed']}; fallback={result['fallbacks']}/60", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schemes", nargs="+", choices=SCHEMES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    rows = pilot.read(ARCHIVE)
    archive = pilot.panel(rows, FROZEN_FIELDS, archive=True)
    for key, row in archive.items():
        ensure(number_matches(row[R03], row[f"nr_r03_prediction_{key[1]}"]), ("Archive target R03 head", key))
    scale = frozen_scale(rows)
    baseline = DATA / S0 / "manifest.csv"
    pending = dict.fromkeys(args.schemes)
    print(f"Waiting for 60 byte-verifiable S0 images and candidate panel(s): {tuple(pending)}", flush=True)
    while pending:
        available = [scheme for scheme in pending if ready(DATA / scheme / "manifest.csv", scheme, 60)]
        if available and ready(baseline, S0, 60):
            base_verified = materialized(baseline, S0, archive)
            for scheme in available:
                manifest = DATA / scheme / "manifest.csv"
                inventory = materialized(manifest, scheme, archive)
                compare_packets(base_verified, inventory)
                output = OUT / scheme
                scores = output / "scores.csv"
                if not already_scored(manifest, scores):
                    print(f"Scoring verified panel {scheme}", flush=True)
                    subprocess.run([sys.executable, "-B", str(HERE / "score_local.py"),
                                    "--manifest", str(manifest), "--output", str(scores),
                                    "--device", args.device,
                                    "--reference-pins", str(WORK / "confirmation_pins.csv")], check=True)
                evaluate(scheme, manifest, baseline, archive, inventory, base_verified, scale, output)
                del pending[scheme]
        if pending:
            time.sleep(15)


if __name__ == "__main__":
    main()




