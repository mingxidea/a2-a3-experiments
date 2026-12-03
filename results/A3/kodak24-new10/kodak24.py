"""Run strict-budget A3R3 Kodak24 fitting and rendering in two stages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
NEW10 = Path(os.environ.get("A3_NEW10_ROOT", ROOT.parent / "new10-pipeline")).resolve()
sys.path.insert(0, str(NEW10))
import render_new10 as previous

codec, fit = previous.codec, previous.fit
SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
POINTS = {tag: (target, weight) for tag, target, weight in codec.POINTS if tag in ("R020", "R055", "R120", "R160")}
REUSE = {"kodim03", "kodim13", "kodim23"}
PHASES = {"1a": ("R020", "R055", "R120"), "1b": ("R160",)}
LEGACY = NEW10 / "header-ablation"
STYLES = previous.STYLES


def source_image(experiment, source):
    folder = Path(os.environ["VAA_CODE_ROOT"]) / "input/sources"
    alternate = Path(os.environ.get("A3_SOURCE_ROOT", str(folder)))
    return alternate / f"{source}.png"


def input_check(experiment, sources):
    from PIL import Image

    manifest = json.loads((ROOT / "input-sha256.json").read_bytes())
    for source in sources:
        image = source_image(experiment, source)
        fallback = Path(os.environ.get("A3_STAGE1_CONTENT_ROOT", str(experiment.RX / "content")))
        packet = fallback / f"{source}.vup"
        for kind, path in (("png", image), ("vup", packet)):
            if previous.sha(path.read_bytes()) != manifest[source][kind]:
                raise ValueError(f"Pinned Kodak24 input mismatch: {path}")
        meta, theta, _ = experiment.packet.read_packet(packet)
        with Image.open(image) as original:
            size = original.size
        if (size not in ((768, 512), (512, 768)) or (meta["width"], meta["height"]) != size
                or (meta["source_width"], meta["source_height"]) != size or theta.shape != (32768,)
                or meta["bits"] != 8 or meta["rank"] != 1 or meta["projection_seed"] != 0
                or meta["denoise_steps"] != 30 or meta["seed"] != 42):
            raise ValueError(f"Invalid Kodak24 dimensions or codec settings: {source}")
        yield source, meta, theta, packet


def warm_bytes(target):
    return int(round(target * 1000)) * 393216 // 8000


def check_fit(directory, source, tag):
    frame, expected, meta, training = previous.load_point(directory, source, tag)
    target, weight = POINTS[tag]
    if (frame[:4] != b"A3R3" or len(frame) + 11 > warm_bytes(target)
            or training["steps"] != 80 or training["target"] != target or training["lambda_rate"] != weight):
        raise ValueError(f"Wrong A3R3 budget or training protocol: {source} {tag}")
    return frame, expected, meta, training


def ready(directory, source, tag):
    return all((directory / f"{source}-{tag}" / name).is_file()
               for name in ("content.bin", "reference.npy", "training.json"))


def ensure_fits(experiment, seeds, tags):
    import torch
    import receiver

    output = ROOT / "fit"
    for source in seeds:
        if source not in REUSE or "R020" not in tags:
            continue
        check_fit(LEGACY / "fit", source, "R020")
        folder = output / f"{source}-R020"
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("content.bin", "reference.npy", "training.json"):
            src = LEGACY / "fit" / folder.name / name
            dest = folder / name
            if not dest.is_file():
                atomic_copy(src, dest)
            if src.read_bytes() != dest.read_bytes():
                raise ValueError(f"Reused fit mismatch: {dest}")
    pending = {}
    for source in seeds:
        for tag in tags:
            if ready(output, source, tag):
                check_fit(output, source, tag)
            else:
                pending.setdefault(source, []).append(tag)
    if not pending:
        return

    codec.pack, codec.decode = previous.pack_r3, previous.unpack
    fit.checkpoint = previous.budget_checkpoint
    fit.ROOT = ROOT
    cloud = experiment.CLOUD
    runtime = SimpleNamespace(model=cloud / "vaa-r5/models/Qwen-Image", upstream=cloud / "vaa-r5/src/upstream",
                              vaa=cloud / "omni22-cfg-trial-20261120/runtime")
    receiver.native.gpu_identity(runtime)
    backend = receiver.native.AnchorQwen(runtime)
    embeds = backend.embed([seeds[source][0]["caption"] for source in pending])
    torch.manual_seed(42)
    backend.inject(1, codec.K, 0)
    backend.model.enable_gradient_checkpointing()
    for source, points in pending.items():
        meta, seed, packet = seeds[source]
        backend.model.to("cpu")
        receiver.native.codec.clear_memory()
        image = {"image": str(source_image(experiment, source)), "caption": meta["caption"]}
        latent = backend.latents(image, meta["width"], meta["height"], 42)
        backend.model.to("cuda").train()
        embedding = [v.cuda() for v in embeds[meta["caption"]]]
        for tag in points:
            target, weight = POINTS[tag]
            previous.BUDGET = target
            codec.RATE_CEILING = float(np.nextafter(target, np.inf))
            fit.train_point(backend, latent, embedding, source, meta, seed, packet, tag, target, weight)
            check_fit(output, source, tag)


def atomic_copy(source, destination):
    pending = destination.with_suffix(destination.suffix + ".copy")
    shutil.copyfile(source, pending)
    pending.replace(destination)


def prepare(experiment, sources, tags, phase):
    experiment.WORK = ROOT
    experiment.unpack = previous.unpack
    previous.ROOT = ROOT
    plan = ROOT / phase / "prepared.json"
    grid = {(source, tag, style) for source in sources for tag in tags for style in STYLES}
    if plan.is_file():
        archived = json.loads(plan.read_bytes())
        keys = {(r["source"], r["tag"], r["style"]) for r in archived}
        if keys != grid or len(archived) != len(grid):
            raise ValueError(f"Existing stage has a different source/style grid: {plan}")
        # Complete prepared plans are immutable across resume and safe to read through SSH.
        for row in archived:
            stream = (ROOT / row["stream"]).read_bytes()
            if previous.sha(stream) != row["stream_sha256"] or len(stream) != row["installed_bytes"]:
                raise ValueError(f"Existing prepared wire stream is invalid: {row['stream']}")
        previous.collect(phase)
        return archived
    old_rows = {}
    if "R020" in tags and REUSE.intersection(sources):
        old_rows = {(r["source"], r["tag"], r["style"]): r
                    for r in json.loads((LEGACY / "r020/rows.json").read_bytes())}
    registry = {r["id"]: r["bank_sha256"]
                for r in json.loads((experiment.RX / "manifest.json").read_bytes())["styles"]}
    rows = []
    for source in sources:
        for tag in tags:
            frame, expected, meta, training = check_fit(ROOT / "fit", source, tag)
            for row in experiment.prepare(phase, tag, source, STYLES, frame, expected):
                if row["max_abs_error"] != 0 or row["installed_bytes"] > warm_bytes(POINTS[tag][0]):
                    raise ValueError(f"Wire validation failed: {source} {tag}")
                style = row["style"]
                reused = tag == "R020" and source in REUSE
                path = f"{phase}/out/{row['key']}/{style}.png"
                row.update(image=path, receipt=Path(path).with_suffix(".json").as_posix(), reused=reused,
                           packet_format="A3R3", container="A3R3", receiver_exact=True,
                           family="rd_k32768_a3r3", installed_bpp=row["bpp"], target_bpp=POINTS[tag][0],
                           selected_step=training["selected_step"], source_pixels=393216,
                           content_frame_bytes=len(frame), content_frame_sha256=previous.sha(frame),
                           style_sha256=registry[style], content_envelope_bytes=5, style_request_bytes=6,
                           sampler_sigma=1, cfg=4, seed=42, denoise_steps=30, content_gain=1, style_gain=1)
                if reused:
                    old = old_rows[source, tag, style]
                    prior = NEW10 / old["image"]
                    if (previous.receipt(prior, row, phase) != old["image_sha256"]
                            or row["stream_sha256"] != old["stream_sha256"]):
                        raise ValueError(f"Old R020 image receipt mismatch: {prior}")
                    target = ROOT / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    for old_file, new_file in ((prior, target), (prior.with_suffix(".json"), target.with_suffix(".json"))):
                        if not new_file.is_file() or new_file.read_bytes() != old_file.read_bytes():
                            atomic_copy(old_file, new_file)
                rows.append(row)
    previous.save_json(plan, rows)
    previous.collect(phase)
    return rows


def stage(experiment, stage_id, sources, mode):
    tags = PHASES[stage_id]
    phase = f"stage-{stage_id}"
    all_sources = tuple(sources) == SOURCES
    if stage_id == "1b" and mode == "run" and all_sources:
        stage_one = ROOT / "stage-1a/rows.json"
        if not stage_one.is_file() or len(json.loads(stage_one.read_bytes())) != 720:
            raise RuntimeError("Stage 1A must first pass all 720 receiver receipts")
        previous.ROOT = ROOT
        previous.collect("stage-1a", finish=True)
    if mode in ("run", "fit"):
        seeds = {source: (meta, theta, packet) for source, meta, theta, packet in input_check(experiment, sources)}
        ensure_fits(experiment, seeds, tags)
        if mode == "fit":
            return
    rows = prepare(experiment, sources, tags, phase)
    if mode == "prepare":
        return
    pending = [r for r in rows if not r["reused"]]
    if pending:
        # The historical helper wraps receiver.generate. Restore it before entering another stage.
        import receiver
        generate = receiver.generate
        try:
            experiment.render(phase, pending)
        finally:
            receiver.generate = generate
    previous.collect(phase, finish=True)
    if all_sources:
        expected = len(SOURCES) * len(tags) * len(STYLES)
        print(f"Stage {stage_id} complete: {expected}/{expected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("1a", "1b", "all"), default="all")
    parser.add_argument("--mode", choices=("run", "preflight", "fit", "prepare", "render", "collect"), default="run")
    parser.add_argument("--source", action="append", choices=SOURCES,
                        help="Optional subset for a separate smoke workspace")
    args = parser.parse_args()
    sources = tuple(source for source in SOURCES if not args.source or source in args.source)
    stages = PHASES if args.stage == "all" else (args.stage,)
    previous.ROOT = ROOT
    if args.mode == "collect":
        for stage_id in stages:
            phase = f"stage-{stage_id}"
            if (ROOT / phase / "prepared.json").exists():
                previous.collect(phase)
        return
    experiment = fit.experiment_module()
    if args.mode == "preflight":
        print(f"Verified {len(list(input_check(experiment, sources)))} pinned PNG and VUP inputs", flush=True)
        return
    codec.initialize()
    for stage_id in stages:
        stage(experiment, stage_id, sources, args.mode)


if __name__ == "__main__":
    main()
