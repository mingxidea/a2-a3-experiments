"""Fit, prepare, render and verify the four new Kodak24 A3R3 points."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys

SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
TAGS = ("R015", "R035", "R080", "R220")


def read_rows(path):
    return json.loads(path.read_bytes()) if path.is_file() else []


def load_original(root):
    os.environ.setdefault("A3_NEW10_ROOT", str(root.parent / "new10-pipeline"))
    spec = importlib.util.spec_from_file_location("original_kodak24", root / "kodak24.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    return original


def prepare(original, experiment, sources, tags, input_hashes):
    previous = original.previous
    root = original.ROOT
    phase = "render"
    base = root / phase
    base.mkdir(exist_ok=True)
    plan = base / "prepared.json"
    rows = {(r["source"], r["tag"], r["style"]): r for r in read_rows(plan)}
    experiment.WORK = root
    experiment.unpack = previous.unpack
    bank_records = json.loads((experiment.RX / "manifest.json").read_bytes())["styles"]
    registry = {r["id"]: r for r in bank_records}
    selection = []
    for source in sources:
        reference_path = root / "reference" / f"{source}.png"
        expected_sha = input_hashes[source]["png"]
        if not reference_path.is_file():
            image = original.source_image(experiment, source)
            if previous.sha(image.read_bytes()) != expected_sha:
                raise ValueError(f"Pinned Kodak24 image mismatch: {image}")
            reference_path.parent.mkdir(exist_ok=True)
            original.atomic_copy(image, reference_path)
        if previous.sha(reference_path.read_bytes()) != expected_sha:
            raise ValueError(f"Copied Kodak24 reference mismatch: {reference_path}")
        for tag in tags:
            frame, reference, _, training = original.check_fit(root / "fit", source, tag)
            target, weight = original.POINTS[tag]
            cap = original.warm_bytes(target)
            keys = [(source, tag, style) for style in original.STYLES]
            if not all(key in rows for key in keys):
                for row in experiment.prepare(phase, tag, source, original.STYLES, frame, reference):
                    style = row["style"]
                    image = f"{phase}/out/{row['key']}/{style}.png"
                    row.update(image=image, receipt=Path(image).with_suffix(".json").as_posix(), reused=False,
                               packet_format="A3R3", container="A3R3", receiver_exact=True,
                               family="rd_k32768_a3r3", installed_bpp=row["bpp"], target_bpp=target,
                               lambda_rate=weight, selected_step=training["selected_step"], source_pixels=393216,
                               content_frame_bytes=len(frame), content_frame_sha256=previous.sha(frame),
                               style_sha256=registry[style]["bank_sha256"], content_envelope_bytes=5, style_request_bytes=6,
                               sampler_sigma=1, cfg=4, seed=42, denoise_steps=30, content_gain=1, style_gain=1)
                    rows[source, tag, style] = row
            for key in keys:
                row = rows[key]
                path = root / row["stream"]
                stream = path.read_bytes()
                if (len(stream) != row["installed_bytes"] or len(stream) != len(frame) + 11
                        or len(stream) > cap or row["max_abs_error"] != 0
                        or previous.sha(stream) != row["stream_sha256"]
                        or row["content_frame_sha256"] != previous.sha(frame)
                        or row["style_sha256"] != registry[key[2]]["bank_sha256"]
                        or list(experiment.wire.unpack(path)) !=
                        [(1, frame), (3, bytes([experiment.wire.STYLES.index(key[2])]))]):
                    raise ValueError(f"Invalid or stale installed stream: {path}")
                first_use = path.with_name(path.name.replace(".installed.bin", ".first-use.bin"))
                cold_stream = first_use.read_bytes()
                bank = experiment.RX / registry[key[2]]["bank"]
                cold_frames = list(experiment.wire.unpack(first_use))
                if (len(cold_frames) != 3 or cold_frames[0] != (1, frame)
                        or cold_frames[1] != (2, bank.read_bytes())
                        or cold_frames[2] != (3, bytes([experiment.wire.STYLES.index(key[2])]))):
                    raise ValueError(f"Invalid first-use stream: {first_use}")
                row.update(reference=reference_path.relative_to(root).as_posix(), reference_sha256=expected_sha,
                           first_use_stream=first_use.relative_to(root).as_posix(), first_use_bytes=len(cold_stream),
                           first_use_stream_sha256=previous.sha(cold_stream))
                selection.append(row)
    previous.save_json(plan, sorted(rows.values(), key=lambda r: (r["source"], r["tag"], r["style"])))
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kodak-root", type=Path, required=True, help="Pinned original kodak24-new10 directory")
    parser.add_argument("--work", type=Path, required=True, help="Independent experiment output directory")
    parser.add_argument("--source", action="append", choices=SOURCES)
    parser.add_argument("--point", action="append", choices=TAGS)
    parser.add_argument("--mode", choices=("preflight", "fit", "prepare", "render", "collect", "run"), default="run")
    args = parser.parse_args()
    sources = tuple(source for source in SOURCES if not args.source or source in args.source)
    tags = tuple(tag for tag in TAGS if not args.point or tag in args.point)
    archived = args.kodak_root.resolve()
    work = args.work.resolve()
    if work == archived or archived in work.parents or work in archived.parents:
        parser.error("--work must be separate from --kodak-root")
    original = load_original(archived)
    official = {tag: (target, weight) for tag, target, weight in original.codec.POINTS}
    original.POINTS = {tag: official[tag] for tag in TAGS if tag != "R015"}
    original.POINTS["R015"] = (.015, official["R020"][1])
    original.REUSE = set()
    original.previous.ROOT = work

    if args.mode == "collect":
        with (work / ".collect.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            original.previous.collect("render")
        return

    experiment = original.fit.experiment_module()
    if args.mode in ("preflight", "run", "fit"):
        seeds = {source: (meta, theta, packet)
                 for source, meta, theta, packet in original.input_check(experiment, sources)}
    original.codec.initialize()
    if args.mode == "preflight":
        registry = {row["id"]: row for row in json.loads((experiment.RX / "manifest.json").read_bytes())["styles"]}
        for style in original.STYLES:
            record = registry[style]
            bank = experiment.RX / record["bank"]
            if original.previous.sha(bank.read_bytes()) != record["bank_sha256"]:
                raise ValueError(f"Pinned style bank mismatch: {style}")
        print(f"Verified {len(seeds)} source PNG/VUP pairs and {len(original.STYLES)} receiver style banks")
        for tag in tags:
            target, weight = original.POINTS[tag]
            print(f"{tag}: {original.warm_bytes(target)} installed bytes, lambda={weight:g}")
        return

    work.mkdir(parents=True, exist_ok=True)
    original.ROOT = work
    with (work / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode in ("fit", "run"):
            original.ensure_fits(experiment, seeds, tags)
        if args.mode == "fit":
            return
        input_hashes = json.loads((archived / "input-sha256.json").read_bytes())
        rows = prepare(original, experiment, sources, tags, input_hashes)
        if args.mode == "prepare":
            return

        import receiver
        generate, argv = receiver.generate, sys.argv
        try:
            experiment.render("render", rows)
        finally:
            receiver.generate, sys.argv = generate, argv

        with (work / ".collect.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            original.previous.collect("render")
        completed = {(r["source"], r["tag"], r["style"])
                     for r in read_rows(work / "render" / "rows.json")}
        missing = {(r["source"], r["tag"], r["style"]) for r in rows} - completed
        if missing:
            raise RuntimeError(f"Missing verified render receipts: {sorted(missing)}")


if __name__ == "__main__":
    main()
