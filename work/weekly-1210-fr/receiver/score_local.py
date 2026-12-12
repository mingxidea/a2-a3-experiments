"""Verify downloaded A7 receipts and score one scheme with the frozen Windows backend."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
from math import isclose
import subprocess
import sys
from types import SimpleNamespace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--input-is-local", action="store_true", help="Use a historical hash-bound local inventory")
    p.add_argument("--asset-root", type=Path)
    p.add_argument("--reference-pins", type=Path, help="CSV with source and reference_sha256 for this panel")
    p.add_argument("--resume-backend", type=Path, help="Resume a hash-matched frozen worker cache directory")
    args = p.parse_args()
    repo = Path(__file__).resolve().parents[3]
    upstream = Path(__file__).resolve().parents[1] / "upstream"
    driver = repo / "results/A7/ultralow-efficiency/score_local_backends.py"
    sys.path[:0] = [str(driver.parent), str(upstream / "stage0")]
    import score_local_backends as backend
    sys.path[:0] = [entry for entry in backend.environment(args.device)["PYTHONPATH"].split(os.pathsep) if entry]
    import baseline

    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = backend.read_csv(args.manifest)
    sources = repo / "experiments/kodak_style_routes/full24/input/sources"
    pin_rows = backend.read_csv(args.reference_pins or upstream / "stage1_pilot/S0_baseline/scores.csv")
    reference_hashes = {}
    for row in pin_rows:
        source, digest = row["source"], row["reference_sha256"]
        if reference_hashes.setdefault(source, digest) != digest:
            raise ValueError(f"Conflicting reference hashes for {source}")
    asset_root = (args.asset_root or repo).resolve()
    diagnostic = not args.input_is_local and rows[0]["scheme"].startswith("No_Style")
    expected_schedules = {
        "S1_half_amplitude": ([1.3, 0.725], [0.6, 1.05], [0.75, 0.65], [0.2, 0.7], 0, 1),
        "S1_quarter_amplitude": ([1.15, 0.8625], [0.8, 1.025], [0.7, 0.65], [0.2, 0.7], 0, 1),
        "Early_content_only": ([1.3, 1.0], [1, 1], [0.65, 0.65], [0.2, 0.7], 0, 1),
        "No_Style_S0": ([1, 1], [0, 0], [0.65, 0.65], [0, 1], 30, 1),
        "No_Style_S1": ([1.6, 0.45], [0, 0], [0.65, 0.65], [0.2, 0.7], 30, 1),
        "T2_uniform_relaxed__S0_baseline": ([1, 1], [1, 1], [0.65, 0.65], [0, 1], 0, 1),
        "T2_uniform_relaxed__S1_early_content_ramp": ([1.6, 0.45], [0.2, 1.1], [0.85, 0.65], [0.2, 0.7], 0, 1),
    }
    expected_schedules["No_Style"] = expected_schedules["No_Style_S0"]
    for name in ("No_Style_S0", "No_Style_S1"):
        expected_schedules[name + "_extra_rates"] = expected_schedules[name]
    expected_schedules["Early_content_only_extra_rates"] = expected_schedules["Early_content_only"]
    required_wire = ("input_sha256", "first_use_sha256", "theta_sha256", "content_frame_sha256",
                     "style_sha256", "installed_bytes", "first_use_bytes", "max_abs_error")
    for row in rows:
        if args.input_is_local:
            row["image"] = str((asset_root / row["image"]).resolve())
            row["reference"] = str((asset_root / row["reference"]).resolve())
            continue
        base = args.manifest.parent
        image_rel = PurePosixPath(row["image"]).parts[-2:]
        image = (base.joinpath(*image_rel)).resolve(strict=True)
        receipt_path = image.with_suffix(".json")
        receipt = json.loads(receipt_path.read_bytes())
        if any(row[key] != receipt[key] for key in ("source", "tag", "style", "scheme")):
            raise ValueError(f"Receipt identity mismatch: {image}")
        schedule = tuple(receipt["schedule"][key] for key in
                         ("content", "style", "alpha", "transition", "neutral_steps", "gamma"))
        expected = expected_schedules[row["scheme"]]
        weights_match = all(len(actual) == len(wanted) and all(isclose(a, b, abs_tol=1e-14, rel_tol=0)
                            for a, b in zip(actual, wanted)) for actual, wanted in zip(schedule[:4], expected[:4]))
        if (not weights_match or schedule[4:] != expected[4:] or receipt["seed"] != 42
                or receipt["denoise_steps"] != 30 or receipt["cfg"] != 4
                or receipt["native_sigmas"] != receipt["used_sigmas"]):
            raise ValueError(f"Unexpected frozen schedule or sampler configuration: {image}")
        reference = sources / (row["source"] + ".png")
        reference_hash = backend.sha(reference)
        if reference_hash != reference_hashes[row["source"]]:
            raise ValueError(f"Reference image differs from archived S0: {reference}")
        row.update(image=str(image), receipt=str(receipt_path), reference=str(reference),
                   image_sha256=receipt["output_sha256"], reference_sha256=reference_hash)
        row.update({k: receipt[k] for k in required_wire})
        if (row["max_abs_error"] != 0 or any(float(row[k + "_bpp"]) != row[k + "_bytes"] * 8 / 393216
                                             for k in ("installed", "first_use"))):
            raise ValueError(f"Invalid wire accounting: {image}")

    inputs = out.with_suffix(".inputs.csv")
    backend.write_csv(inputs, rows)
    if not args.input_is_local:
        asset_root = repo
    frozen = out.with_suffix(".frozen.csv")
    invocation = [sys.executable, "-B"]
    if args.resume_backend:
        resume = args.resume_backend.resolve(strict=True)
        if resume.parent != out.parent / ".local-backend":
            raise ValueError("The resume directory must belong to this output panel")
        snapshot = json.loads((resume / "inputs.json").read_bytes())
        _, expected_snapshot = backend.inventory(SimpleNamespace(input=inputs, asset_root=asset_root))
        if snapshot != expected_snapshot:
            raise ValueError("The resume directory belongs to a different manifest")
        # The pinned driver always creates a directory. Select the existing, matched cache once.
        selection = (
            "import pathlib,runpy,sys,tempfile; resume=pathlib.Path(sys.argv.pop(1)); "
            "original=tempfile.mkdtemp; "
            "tempfile.mkdtemp=lambda *a,**k: (str(resume) if k.get('prefix')=='run-' "
            "and pathlib.Path(k['dir'])==resume.parent else original(*a,**k)); "
            "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
        )
        invocation.extend(["-c", selection, str(resume)])
    subprocess.run([*invocation, str(driver), "--input", str(inputs), "--asset-root", str(asset_root),
                    "--output", str(frozen), "--device", args.device], check=True)
    receipt = json.loads((out.parent / "official_nr_receipt.json").read_bytes())
    if receipt["inputs_sha256"] != backend.sha(inputs) or receipt["points_sha256"] != backend.sha(frozen):
        raise ValueError("Invalid frozen local-backend receipt")
    fr = baseline.FullReference(args.device, str(backend.first_file(
        repo / "work/a2-codec-deps/torch/hub/checkpoints/DISTS_weights-f5e65c96.pth",
        backend.BACKUP / "work/a2-codec-deps/torch/hub/checkpoints/DISTS_weights-f5e65c96.pth").parents[1]),
        include_rgb_ms=True)
    originals = {r["id"]: r for r in rows}
    scores = backend.read_csv(frozen)
    table = {(r["source"], r["tag"], r["style"]): r for r in scores}
    style_keys = ("nr_r03_", "csd_", "target_rank_cpu")
    for row in scores:
        row.update(originals[row["id"]])
        row.update(fr.score(Path(row["image"]), Path(row["reference"])))
        if not diagnostic and not args.input_is_local:
            others = [float(other["nr_r03_prediction_" + row["style"]]) for (s, t, st), other in table.items()
                      if s == row["source"] and t == row["tag"] and st != row["style"]]
            if len(others) != 3:
                raise ValueError(f"Expected four style cells for {row['source']} {row['tag']}")
            own = float(row["nr_r03_target_style_score"])
            row["nr_r03_selectivity_pilot4"] = sum((own > other) + 0.5 * (own == other) for other in others) / 3
        if diagnostic:
            for key in tuple(row):
                if key.startswith(style_keys):
                    del row[key]
    backend.write_csv(out, scores)
    receipt.update(scores_sha256=backend.sha(out), manifest_sha256=backend.sha(args.manifest),
                   stage0_worker_sha256=backend.sha(baseline.__file__), stage0_weights=fr.weights)
    backend.write_json(out.with_suffix(".receipt.json"), receipt)


if __name__ == "__main__":
    main()


