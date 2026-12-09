"""Replay the frozen Kodak24 intact protocol on the four A6 operating points."""
import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

import numpy as np
import PIL
import torch

import fr_r03_io as io


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=io.REPO, help="Frozen A4 source checkout")
    p.add_argument("--a6", type=Path, default=io.HERE.parent)
    p.add_argument("--artifact-root", type=Path, help="Root containing the A4 release checkpoint paths")
    p.add_argument("--weight-dir", type=Path, help="Directory containing the official KonIQ checkpoint")
    p.add_argument("--archive", type=Path)
    p.add_argument("--reference-dir", type=Path)
    p.add_argument("--anchor-dir", type=Path, help="Historical render root, or the A5 R015 gallery root")
    p.add_argument("--baseline-root", type=Path, help="Checkout containing A2 and A5 reconstruction PNGs")
    p.add_argument("--out", type=Path, default=io.HERE)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    a.model_repo = a.repo.resolve()
    a.artifact_root = (a.artifact_root or a.repo).resolve()
    a.weight_dir = (a.weight_dir or a.repo / "work/topiq/weights").resolve()
    a.archive = (a.archive or a.repo / io.ARCHIVE_REL).resolve()
    a.reference_dir = (
        a.reference_dir or a.repo / "experiments/kodak_style_routes/full24/input/sources"
    ).resolve()
    a.anchor_dir = (a.anchor_dir or a.repo / "results/A5/a3-lowrate-images").resolve()
    a.baseline_root = (a.baseline_root or a.repo).resolve()
    a.freeze = a.artifact_root / io.FREEZE_REL
    a.freeze_sha256 = io.PINS["freeze"]
    io.require(a.batch_size >= 1 and a.threads >= 1, "Batch size and threads must be positive")
    return a


def load(a):
    sys.path.insert(0, str(a.model_repo / io.A4_REL))
    if os.name == "nt":
        # Several frozen training modules import POSIX fcntl at module scope.
        # Intact inference uses no training/cache locks. Any attempt to use one still fails.
        sys.modules.setdefault("fcntl", ModuleType("fcntl"))
    import kodak_models as km

    io.require(
        io.git_blob(Path(km.__file__).read_bytes().replace(b"\r\n", b"\n"))
        == "ed48bfbb7c98f13ae38dce4bd3014480384cdc94",
        "Frozen kodak_models.py differs",
    )
    torch.set_default_dtype(torch.float32)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lock, paths, selection = km.lock_files(a)
    files = {
        **paths,
        "freeze": a.freeze,
        "koniq": a.weight_dir / io.KONIQ,
        "selection": a.artifact_root / lock["content"]["selection_receipt_path"],
    }
    hashes = {k: io.sha(p) for k, p in files.items()}
    for k in ("anchors", "alphas", "coefficients"):
        hashes[k] = selection[k + "_sha256"]
    io.require(hashes == io.PINS and tuple(km.STYLES) == io.STYLES, "Frozen asset or style order differs")
    models, encoder, head, kind, calibration = km.load_models(a, lock, paths, selection)
    io.require(
        kind == "f0"
        and len(calibration["feature_names"]) == 35
        and all(spec[1] == (256, "square") for spec in models.values()),
        "Wrong scoring geometry or head",
    )
    return Scorer(km, models, encoder, head, a.device), hashes, calibration


class Scorer:
    def __init__(self, km, models, encoder, head, device):
        from fr_content import encode_images, pair_features
        from fr_r03_content import score_axes

        self.km, self.models, self.encoder, self.head, self.device = km, models, encoder, head, device
        self.encode, self.pair, self.axes = encode_images, pair_features, score_axes

    def pyramid(self, images):
        return self.encode(self.encoder, self.km.stack_content(images, self.device))

    def features(self, targets, ref_pyramid):
        refs = [r.expand(len(targets), -1, -1, -1) for r in ref_pyramid]
        return self.pair(self.pyramid(targets), refs)

    def nr(self, targets):
        return self.km.style_scores(self.models["nr"], targets, None, self.device)

    def intact(self, targets, ref, ref_pyramid):
        fr = self.km.style_scores(self.models["fr"], targets, [ref] * len(targets), self.device)
        axes = self.axes(self.head, self.features(targets, ref_pyramid), fr, with_joint=True)
        joint = axes["joint_score"]
        io.require(not (joint > fr + 1e-6).any().item(), "Hinge increased a prediction")
        scores = torch.cat(
            (self.nr(targets), axes["style_score"], joint, axes["content_score"][:, None]), dim=1
        )
        io.require(
            scores.shape == (len(targets), 31)
            and torch.isfinite(scores).all().item()
            and scores.amin().item() >= 0
            and scores.amax().item() <= 1,
            "Non-finite or out-of-range scores",
        )
        return scores.cpu().numpy()


def read_targets(store, a6, manifest, keys):
    return [store.rgb(a6, manifest[k]["path"], manifest[k]["sha256"]) for k in keys]


def chunks(items, n):
    for start in range(0, len(items), n):
        yield items[start : start + n]


def anchors(root, hist):
    # Prefer one archived image per source. The published A5 gallery provides ten
    # different target styles from kodim01 when the full R015 render tree is offline.
    chosen = []
    for i, src in enumerate(io.SOURCES):
        k = (src, "R015", io.STYLES[i % 10])
        r = hist[k]
        for name in (r["image"], f"{src}-R015/{k[2]}.png", f"targets/{src}-R015/{k[2]}.png"):
            if (root / name).is_file():
                chosen.append((k, name))
                break
    if len(chosen) == 24:
        return chosen
    gallery = [(("kodim01", "R015", s), f"R015/{s}.png") for s in io.STYLES]
    if all((root / name).is_file() for _, name in gallery):
        return gallery
    return chosen


def regression(a, scorer, store, manifest, points, hist, refs, pyr):
    keys = [("kodim03", t, s) for t in io.TAGS[:4] for s in io.STYLES]
    nr_diff = []
    for batch in chunks(keys, a.batch_size):
        nr = scorer.nr(read_targets(store, a.a6, manifest, batch)).cpu().numpy()
        expected = np.array([[points[k][c] for c in io.NR_COLS] for k in batch], dtype=np.float64)
        nr_diff.extend(np.abs(nr - expected).ravel().tolist())
    overlap = anchors(a.anchor_dir, hist)
    anchor_values = []
    for k, name in overlap:
        src = k[0]
        im = store.rgb(a.anchor_dir, name, hist[k]["image_sha256"])
        vals = scorer.intact([im], refs[src], pyr[src])[0, 10:]
        orig = np.asarray([hist[k][c] for c in [*io.FR_COLS, *io.JOINT_COLS, io.CONTENT]], dtype=np.float64)
        dif = np.abs(vals - orig)
        anchor_values.append(
            dict(
                id=hist[k]["id"],
                image_sha256=hist[k]["image_sha256"],
                image_path=name,
                style_max=float(dif[:10].max()),
                joint_max=float(dif[10:20].max()),
                content=float(dif[-1]),
            )
        )
    maximum = max((max(r["style_max"], r["joint_max"], r["content"]) for r in anchor_values), default=None)
    passed = len(nr_diff) == 400 and max(nr_diff) <= 1e-5 and (maximum is None or maximum <= 1e-5)
    result = dict(
        status="PASS" if passed else "FAIL",
        tolerance=1e-5,
        nr=dict(source="kodim03", images=40, scalars=len(nr_diff), max_abs_diff=max(nr_diff)),
        fr=dict(
            images=len(overlap),
            scalars=len(overlap) * 21,
            max_abs_diff=maximum,
            status="checked" if overlap else "unavailable",
            anchors=anchor_values,
            note="R015 archived PNGs" if overlap else "R015 PNGs unavailable at the supplied root",
        ),
    )
    io.write_json(a.out / "phase0_regression_check.json", result)
    io.require(passed, f"Phase 0 failed: NR {max(nr_diff):.8g}, FR {maximum}")
    print(f"Phase 0 PASS: NR {max(nr_diff):.3g}, FR {maximum}, {len(overlap)} R015 anchors", flush=True)
    return result


@torch.inference_mode()
def main(a):
    start = time.perf_counter()
    hist, manifest, points, ref_shas = io.input_maps(a.a6, a.archive)
    scorer, hashes, calibration = load(a)
    inputs = {
        n: io.sha(a.a6 / n)
        for n in (
            "receiver-images.csv",
            "a3_ultralow_points.csv",
            "summary_12rate_full_spectrum.csv",
            "benchmark_005_to_220_frontiers.csv",
            "packet_audit_a3r4.csv",
        )
    }
    inputs["kodak24_8rate_full_metrics_r03.csv"] = io.sha(a.archive)
    io.require(
        [r["tag"] for r in io.read_csv(a.a6 / "summary_12rate_full_spectrum.csv")] == list(io.TAGS),
        "Historical summary tag order differs",
    )
    rows = []
    max_nr, max_nr_target = 0.0, 0.0
    with io.ImageStore() as store:
        refs = {s: store.rgb(a.reference_dir, s + ".png", h) for s, h in ref_shas.items()}
        for row in manifest.values():
            store.raw(a.a6, row["path"], row["sha256"])
        pyr = {s: scorer.pyramid([refs[s]]) for s in io.SOURCES}
        phase0 = regression(a, scorer, store, manifest, points, hist, refs, pyr)
        inference_start = time.perf_counter()
        for src in io.SOURCES:
            keys = [(src, t, s) for t in io.TAGS[:4] for s in io.STYLES]
            for batch in chunks(keys, a.batch_size):
                values = scorer.intact(read_targets(store, a.a6, manifest, batch), refs[src], pyr[src])
                for k, v in zip(batch, values, strict=True):
                    original, image = points[k], manifest[k]
                    i = io.STYLES.index(k[2])
                    archived_nr = np.asarray([original[c] for c in io.NR_COLS], dtype=np.float64)
                    max_nr = max(max_nr, float(np.abs(v[:10] - archived_nr).max()))
                    max_nr_target = max(max_nr_target, abs(float(v[i]) - float(original[io.NR])))
                    out = dict(
                        id=f"{src}-{k[1]}/{k[2]}",
                        source=src,
                        style=k[2],
                        tag=k[1],
                        image_path=image["path"],
                        image_sha256=image["sha256"],
                        reference_sha256=ref_shas[src],
                        installed_bpp=original["installed_bpp"],
                        first_use_bpp=original["first_use_bpp"],
                    )
                    out.update(
                        {
                            io.STYLE: float(v[10 + i]),
                            io.CONTENT: float(v[30]),
                            io.JOINT: float(v[20 + i]),
                            io.HINGE: float(v[10 + i]) - float(v[20 + i]),
                            io.NR: float(original[io.NR]),
                        }
                    )
                    out.update(zip(io.FR_COLS + io.JOINT_COLS, map(float, v[10:30]), strict=True))
                    out.update(zip(io.NR_COLS, archived_nr.tolist(), strict=True))
                    rows.append(out)
            if int(src[-2:]) % 4 == 0:
                print(f"{src}: {len(rows)}/960", flush=True)
        inference_seconds = time.perf_counter() - inference_start
        io.require(
            max(max_nr, max_nr_target) <= 1e-5, f"Full-grid NR replay differs: {max_nr}, {max_nr_target}"
        )
        io.grid(rows, io.TAGS[:4])
        io.selectivity(rows)
        io.check_scores(rows)
        io.write_csv(a.out / io.LOW, rows)
        from aggregate_fr_r03_12rate import benchmark_inputs, score_benchmarks

        baseline = benchmark_inputs(a.a6, a.baseline_root)
        if baseline["status"] == "available":
            baseline = score_benchmarks(baseline, scorer, store, pyr, a.batch_size, ref_shas)
    phase_file = "phase0_regression_check.json"
    device = torch.device(a.device)
    env = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        pillow=PIL.__version__,
        numpy=np.__version__,
        pyiqa=version("pyiqa"),
        torchvision=version("torchvision"),
        device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        dtype="float32",
        threads=torch.get_num_threads(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        batch_size=a.batch_size,
    )
    model_sources = {}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and Path(path).suffix == ".py" and Path(path).resolve().is_relative_to(a.model_repo):
            relative = Path(path).resolve().relative_to(a.model_repo).as_posix()
            if relative.startswith(
                (
                    "results/A4/",
                    "results/A3/new10-pipeline/",
                    "fr-r02/",
                    "style-topiq-r01-training/",
                    "preference_model/",
                )
            ):
                model_sources[relative] = io.sha(path)
    receipt = dict(
        base_commit=io.BASE,
        created_utc=datetime.now(timezone.utc).isoformat(),
        scope=dict(conditions=["intact"], retrained=False, rerendered=False, historical_gate_enforced=False),
        frozen_sha256=hashes,
        calibration=calibration,
        input_tables_sha256=inputs,
        model_sources_sha256=dict(sorted(model_sources.items())),
        historical_git_blob=io.ARCHIVE_BLOB,
        reference_sha256=ref_shas,
        image_sha256={r["id"]: r["image_sha256"] for r in rows},
        styles=list(io.STYLES),
        environment=env,
        phase0={
            "nr_max_abs_diff": phase0["nr"]["max_abs_diff"],
            "fr_max_abs_diff": phase0["fr"]["max_abs_diff"],
        },
        nr_replay=dict(
            images=960,
            scalars=9600,
            max_abs_diff=max_nr,
            target_max_abs_diff=max_nr_target,
            csv_source="frozen A6 NR columns after numerical replay",
        ),
        timings_seconds=dict(inference_960=inference_seconds, total=time.perf_counter() - start),
        outputs_sha256={n: io.sha(a.out / n) for n in (io.LOW, phase_file)},
        baseline=baseline,
    )
    io.write_json(a.out / "inference_receipt.json", receipt)
    print(
        f"Scored 960 intact receivers in {inference_seconds:.1f} s, baseline {baseline['status']}", flush=True
    )


if __name__ == "__main__":
    main(options())
