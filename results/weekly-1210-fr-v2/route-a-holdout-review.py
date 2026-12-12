"""Verify the archived 144-cell holdout evidence and run the frozen paired gate."""
import argparse
import json
from itertools import product
from pathlib import Path
from statistics import fmean
import subprocess
import sys

import numpy as np

from review_v2 import key, load as read, read_rgb, sha, write
from route_a_gate import FLOORS, FR, STYLES, load, verify_pair
from route_a_render import DEV_RATES, HOLDOUT_RATES, HOLDOUT_SOURCES, SCHEDULES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path, help="Extracted holdout evidence root")
    parser.add_argument("out", type=Path)
    parser.add_argument("--require-png", action="store_true", help="Require all 144 downloaded PNGs and replay PSNR")
    parser.add_argument("--pixels-only", action="store_true", help="Replay RGB PSNR before frozen scores arrive")
    parser.add_argument("--require-frozen-workers", action="store_true",
                        help="Require archived frozen evaluator outputs and verify all seven SHA-256 values")
    args = parser.parse_args()
    root = args.holdout
    results = Path(__file__).resolve().parent
    repo = results.parents[1]
    gate = results / "route-a-gate.json" if args.pixels_only else root / "route-a-gate.json"
    gate_bytes = gate.read_bytes()
    local_gate = results / "route-a-gate.json"
    if gate_bytes.replace(b"\r\n", b"\n") != local_gate.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Holdout eligibility gate differs from the independently verified development gate")
    development = json.loads(gate_bytes)
    scheme = development["winner"]
    if (scheme not in SCHEDULES or not scheme.startswith("E")
            or not development["panels"][scheme]["minimum_gate_pass"]):
        raise ValueError("No verified development winner")
    roster = set(product(HOLDOUT_SOURCES, HOLDOUT_RATES, STYLES))
    manifest = root / scheme / "manifest.csv"
    manifest_panel = load(manifest, roster)
    s0_path = results / "route-a-holdout-s0-scores.csv"
    early_path = results / "route-a-holdout-early-scores.csv"
    s0 = load(s0_path, roster)
    qualification = json.loads((root / "s0_equivalence.json").read_bytes())
    old_manifest = root / "S0_baseline/manifest.csv"
    if (qualification["rows"] != 60 or not qualification["passed"]
            or qualification["manifest_sha256"] != sha(old_manifest)
            or tuple(qualification["panel"]) != HOLDOUT_SOURCES):
        raise ValueError("Invalid original 60-cell S0 equivalence proof")
    load(old_manifest, set(product(HOLDOUT_SOURCES, DEV_RATES, STYLES)))
    wire = load(root / "wire_audit.csv", roster)
    old_wire_rows = read(repo / "work/weekly-1210-fr/download/confirmation/wire_audit_12rate.csv")
    old_wire = {key(row): row for row in old_wire_rows if key(row) in roster}
    if len(old_wire) != len(roster):
        raise ValueError("Original packet wire audit does not cover the holdout")
    early = load(early_path, roster)
    verify_pair(early, s0, True)
    scores = root / "scores" / scheme / "scores.csv"
    worker_receipt = None
    if args.pixels_only:
        score_panel = None
    else:
        receipt = json.loads(scores.with_suffix(".receipt.json").read_bytes())
        if receipt["manifest_sha256"] != sha(manifest) or receipt["scores_sha256"] != sha(scores):
            raise ValueError("Holdout score receipt does not bind the manifest and scores")
        score_panel = load(scores, roster)
        verify_pair(score_panel, s0, True)
        frozen_workers = scores.with_name("scores_frozen")
        if frozen_workers.exists() or args.require_frozen_workers:
            expected_workers = {"points.csv", "official_nr_receipt.json", "free_inputs.csv", "free_a5.csv",
                                "free_a5.receipt.json", "free_lpips.csv", "free_clipcsd.csv"}
            hashes = receipt["frozen_files_sha256"]
            if hashes.keys() != expected_workers:
                raise ValueError("Frozen score receipt does not identify the seven evaluator outputs")
            if any(sha(frozen_workers / name) != digest for name, digest in hashes.items()):
                raise ValueError("Frozen evaluator outputs mismatch their signed hashes")
            official = json.loads((frozen_workers / "official_nr_receipt.json").read_bytes())
            if official["rows"] != len(roster) or official["points_sha256"] != hashes["points.csv"]:
                raise ValueError("Official frozen worker receipt does not match points")
            worker_receipt = dict(records=len(roster), scores_sha256=receipt["scores_sha256"],
                                  score_receipt_sha256=sha(scores.with_suffix(".receipt.json")),
                                  verified_files_sha256=hashes)
    wire_fields = ("input_sha256", "first_use_sha256", "content_frame_sha256", "theta_sha256",
                   "style_sha256", "installed_bytes", "first_use_bytes")
    ext = sha(results / "route_a_render.py")
    schedule = SCHEDULES[scheme]
    reference_root = repo / "experiments/kodak_style_routes/full24/input/sources"
    references = {}
    pixel_rows = []
    for cell, entry in sorted(manifest_panel.items()):
        source, tag, style = cell
        path = root / scheme / f"{source}-{tag}" / f"{style}.json"
        row = json.loads(path.read_bytes())
        if (key(row) != cell or row["scheme"] != scheme or entry["scheme"] != scheme
                or row["extension_sha256"] != ext
                or any(float(entry[k]) != float(row[k]) for k in ("installed_bpp", "first_use_bpp"))
                or any(str(row[k]) != str(table[cell][k]) for table in (wire, old_wire) for k in wire_fields)
                or row["max_abs_error"] != 0
                or any(float(row[k + "_bpp"]) != row[k + "_bytes"] * 8 / 393216 for k in ("installed", "first_use"))):
            raise ValueError(f"Holdout receipt differs from frozen packet or manifest: {cell}")
        if score_panel:
            score = score_panel[cell]
            if (score["scheme"] != scheme or score["image_sha256"] != row["output_sha256"]
                    or entry["id"] != score["id"]
                    or any(str(row[k]) != str(score[k]) for k in wire_fields)):
                raise ValueError(f"Holdout receipt differs from frozen score: {cell}")
        actual = row["schedule"]
        fields = tuple(tuple(actual[k]) for k in ("content", "style", "alpha", "transition"))
        if (fields != schedule[:4] or actual["neutral_steps"] != schedule[4] or actual["gamma"] != 1
                or row["seed"] != 42 or row["cfg"] != 4 or not row["native_cfg"]
                or row["denoise_steps"] != 30 or row["native_sigmas"] != row["used_sigmas"]):
            raise ValueError(f"Holdout schedule mismatch: {cell}")
        png = path.with_suffix(".png")
        if not png.exists():
            if args.require_png or args.pixels_only:
                raise ValueError(f"Missing holdout PNG: {cell}")
            continue
        if sha(png) != row["output_sha256"]:
            raise ValueError(f"Downloaded holdout PNG differs from frozen score: {cell}")
        if source not in references:
            reference = reference_root / f"{source}.png"
            if sha(reference) != s0[cell]["reference_sha256"]:
                raise ValueError(f"Local reference differs from frozen score: {source}")
            references[source] = read_rgb(reference)
        target = read_rgb(png)
        original = references[source]
        if target.shape != original.shape or original.shape[0] * original.shape[1] != 393216:
            raise ValueError(f"Downloaded holdout PNG has a different native shape: {cell}")
        mse = float(np.square(original - target).mean())
        if mse <= 0:
            raise ValueError(f"Degenerate PSNR replay: {cell}")
        replayed = 10 * np.log10(255 ** 2 / mse)
        pixel = dict(source=source, tag=tag, style=style, image_sha256=row["output_sha256"],
                     reference_sha256=s0[cell]["reference_sha256"], psnr_replayed=replayed)
        if score_panel:
            official = float(score["psnr_db"])
            if abs(replayed - official) > 1e-9:
                raise ValueError(f"Downloaded holdout PNG PSNR differs from frozen score: {cell}")
            pixel.update(psnr_frozen=official, difference=replayed - official)
        pixel_rows.append(pixel)
    if args.pixels_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, pixel_rows)
        replay = {key(row): row["psnr_replayed"] for row in pixel_rows}
        endpoints = []
        for source in HOLDOUT_SOURCES:
            for label, baseline in (("S0_baseline", s0), ("Early_content_only", early)):
                lo, hi = (fmean(replay[source, rate, st] for st in STYLES) for rate in ("R015", "R220"))
                old_lo, old_hi = (fmean(float(baseline[source, rate, st]["psnr_db"]) for st in STYLES)
                                  for rate in ("R015", "R220"))
                endpoints.append(dict(source=source, baseline=label, styles=len(STYLES),
                                      e3_r015=lo, e3_r220=hi, e3_gain=hi-lo,
                                      baseline_r015=old_lo, baseline_r220=old_hi, baseline_gain=old_hi-old_lo,
                                      gain_delta_vs_baseline=(hi-lo)-(old_hi-old_lo)))
        write(args.out.with_name("route-a-holdout-psnr-endpoints.csv"), endpoints)
        print(f"Verified {len(pixel_rows)} physical holdout PNGs and replayed RGB PSNR")
        return
    subprocess.run([sys.executable, "-B", str(results / "route_a_gate.py"), str(s0_path), str(early_path),
                    str(args.out), "--holdout-gate", str(gate), "--candidate", scheme, str(scores)], check=True)
    by_source = []
    for source in HOLDOUT_SOURCES:
        cells = sorted(cell for cell in roster if cell[0] == source)
        for label, baseline in (("S0_baseline", s0), ("Early_content_only", early)):
            for metric, direction in FR.items():
                def gain(table):
                    return fmean(direction * (float(table[source, "R220", style][metric])
                                              - float(table[source, "R015", style][metric])) for style in STYLES)

                new, old = gain(score_panel), gain(baseline)
                by_source.append(dict(source=source, baseline=label, metric=metric, contrast="R015_to_R220",
                                      pairs=len(STYLES), candidate=new, baseline_value=old, delta=new-old))
            for metric in FLOORS:
                new = fmean(float(score_panel[cell][metric]) for cell in cells)
                old = fmean(float(baseline[cell][metric]) for cell in cells)
                by_source.append(dict(source=source, baseline=label, metric=metric, contrast="all_12_rates",
                                      pairs=len(cells), candidate=new, baseline_value=old, delta=new-old))
    if worker_receipt:
        args.out.with_name("route-a-holdout-worker-verification.json").write_text(
            json.dumps(worker_receipt, indent=2) + "\n", encoding="utf-8")
    write(args.out.with_name("route-a-holdout-source-comparison.csv"), by_source)
    write(args.out.with_name("route-a-holdout-psnr-replay.csv"), pixel_rows)
    if pixel_rows:
        print(f"RGB PSNR replay: {len(pixel_rows)} images, max absolute delta "
              f"{max(abs(row['difference']) for row in pixel_rows):.3g} dB")


if __name__ == "__main__":
    main()
