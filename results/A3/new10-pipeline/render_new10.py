"""Render the frozen new-ten grid and evaluate compact A3R3 headers."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent
RD = Path(os.environ.get("A3_RD_ROOT", ROOT.parent / "rd-k32768")).resolve()
sys.path.insert(0, str(RD))
import codec
import fit

STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
REUSE = {"Pop_Art", "3D_Chibi"}
FORMAT2_PACK = codec.pack
FORMAT2_DECODE = codec.decode
ORIGINAL_CHECKPOINT = fit.checkpoint
BUDGET = .020


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def segments(frame):
    magic, header_len, cdf_len = codec.PREFIX.unpack_from(frame)
    end = len(frame) - codec.CHECKSUM_BYTES
    header_end = codec.PREFIX.size + header_len
    cdf_end = header_end + cdf_len
    if (magic not in (b"A3R2", b"A3R3") or end - cdf_end < 8
            or hashlib.sha256(frame[:end]).digest() != frame[end:]):
        raise ValueError("Corrupt A3 content frame")
    return magic, frame[codec.PREFIX.size:header_end], frame[header_end:cdf_end], frame[cdf_end:end]


def serialize(magic, header, cdf, payload):
    data = codec.PREFIX.pack(magic, len(header), len(cdf)) + header + cdf + payload
    return data + hashlib.sha256(data).digest()


def to_r3(frame):
    magic, header, cdf, payload = segments(frame)
    if magic != b"A3R2":
        raise ValueError("Expected A3R2")
    return serialize(b"A3R3", zlib.compress(header, 9), cdf, payload)


def unpack(frame):
    if frame.startswith(b"A3R3"):
        _, header, cdf, payload = segments(frame)
        frame = serialize(b"A3R2", zlib.decompress(header), cdf, payload)
    return FORMAT2_DECODE(frame)


def pack_r3(meta, codes, scale, cdf, offset):
    return to_r3(FORMAT2_PACK(meta, codes, scale, cdf, offset))


def load_point(directory, source, tag):
    path = directory / f"{source}-{tag}"
    frame = (path / "content.bin").read_bytes()
    reference = np.load(path / "reference.npy", allow_pickle=False)
    training = json.loads((path / "training.json").read_bytes())
    meta, decoded = unpack(frame)
    if reference.dtype != np.dtype("<f4") or not np.array_equal(decoded, reference):
        raise ValueError(f"rANS verification failed at {path}")
    if codec.measured_bpp(frame, meta) != training["measured_bpp"]:
        raise ValueError(f"Measured bpp mismatch at {path}")
    return frame, reference, meta, training


def reframe(sources, points):
    output = ROOT / "header-ablation"
    accounting = []
    for source in sources:
        for tag, target, _ in points:
            old, reference, meta, _ = load_point(RD / "fit", source, tag)
            compact = to_r3(old)
            new_meta, decoded = unpack(compact)
            _, h2, cdf2, payload2 = segments(old)
            _, h3, cdf3, payload3 = segments(compact)
            if (meta != new_meta or not np.array_equal(decoded, reference)
                    or (cdf2, payload2) != (cdf3, payload3)):
                raise ValueError(f"Same-content comparison failed: {source} {tag}")
            path = output / "same-content" / f"{source}-{tag}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(compact)
            rate = codec.measured_bpp(old, meta)
            new_rate = codec.measured_bpp(compact, meta)
            accounting.append(dict(source=source, tag=tag, nominal_bpp=target,
                a3r2_header_bytes=len(h2), a3r3_header_bytes=len(h3),
                header_saved_bytes=len(h2)-len(h3), a3r2_frame_bytes=len(old),
                a3r3_frame_bytes=len(compact), cdf_bytes=len(cdf3), rans_payload_bytes=len(payload3),
                a3r2_installed_bpp=rate, a3r3_installed_bpp=new_rate, saved_bpp=rate-new_rate,
                a3r2_sha256=sha(old), a3r3_sha256=sha(compact), max_abs_error=0,
                compact_packet=path.relative_to(ROOT).as_posix()))
    destination = output / "same-content.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(accounting[0]))
        writer.writeheader()
        writer.writerows(accounting)


def budget_checkpoint(backend, z, emb, meta, theta, scale, prior, index, target, step):
    # Calibrate to the closest achievable packet size on the feasible side.
    low, high = scale / 8, scale * 8
    best = None
    for trial in (scale, high, low):
        frame, _ = fit.encode(meta, theta, trial, prior, index)
        bpp = codec.measured_bpp(frame, meta)
        if bpp <= BUDGET and (best is None or bpp > best[0]):
            best = bpp, trial
    for _ in range(20):
        trial = (low * high) ** .5
        frame, _ = fit.encode(meta, theta, trial, prior, index)
        bpp = codec.measured_bpp(frame, meta)
        if bpp > BUDGET:
            low = trial
        else:
            high = trial
            if best is None or bpp > best[0]:
                best = bpp, trial
    if best is None:
        raise ValueError(f"No feasible {BUDGET} bpp packet at checkpoint {step}")
    outcome = ORIGINAL_CHECKPOINT(backend, z, emb, meta, theta, best[1], prior, index, target, step)
    frame, _ = fit.encode(meta, theta, scale, prior, index)
    outcome[0].update(learned_scale=scale, learned_scale_bpp=codec.measured_bpp(frame, meta))
    return outcome


def refit(experiment, sources, use_r3=True):
    import receiver
    import torch
    from types import SimpleNamespace

    codec.pack, codec.decode = (pack_r3 if use_r3 else FORMAT2_PACK), unpack
    # The original routine uses '< ceiling'. Next representable float implements <= 0.020.
    codec.RATE_CEILING = float(np.nextafter(BUDGET, float("inf")))
    fit.checkpoint = budget_checkpoint
    fit.ROOT = ROOT / ("header-ablation" if use_r3 else "header-ablation/a3r2")
    seeds = {source: fit.read_seed(experiment, source) for source in sources}
    needed = [source for source in sources
              if not all((fit.ROOT / "fit" / f"{source}-R020" / name).is_file()
                         for name in ("training.json", "content.bin", "reference.npy"))]
    if not needed:
        return
    cloud = experiment.CLOUD
    runtime = SimpleNamespace(model=cloud / "vaa-r5/models/Qwen-Image",
                              upstream=cloud / "vaa-r5/src/upstream",
                              vaa=cloud / "omni22-cfg-trial-20261120/runtime")
    receiver.native.gpu_identity(runtime)
    backend = receiver.native.AnchorQwen(runtime)
    embeds = backend.embed([seeds[source][0]["caption"] for source in needed])
    torch.manual_seed(42)
    (rank, projection_seed), = {(meta["rank"], meta["projection_seed"]) for meta, _, _ in seeds.values()}
    backend.inject(rank, codec.K, projection_seed)
    backend.model.enable_gradient_checkpointing()
    for source in needed:
        meta, seedvec, seed_path = seeds[source]
        previous = json.loads((RD / "fit" / f"{source}-R020/training.json").read_bytes())
        if sha(seedvec.astype("<f4").tobytes()) != previous["initial_theta_sha256"]:
            raise ValueError(f"Refit Stage 1 seed differs from old fit for {source}")
        backend.model.to("cpu")
        receiver.native.codec.clear_memory()
        row = dict(image=str(Path(os.environ["VAA_CODE_ROOT"]) / "input/sources" / f"{source}.png"),
                   caption=meta["caption"])
        z = backend.latents(row, meta["width"], meta["height"], 42)
        backend.model.to("cuda").train()
        emb = [value.cuda() for value in embeds[meta["caption"]]]
        fit.train_point(backend, z, emb, source, meta, seedvec, seed_path, "R020", BUDGET, codec.POINTS[0][2])


def receipt(path, row, phase):
    metadata = json.loads(path.with_suffix(".json").read_bytes())
    digest = sha(path.read_bytes())
    adapter = (ROOT / phase / f"receiver-{row['k']}-{row['width']}x{row['height']}"
               / "content" / (row["key"] + ".vup"))
    expected = dict(source_id=row["key"], style_id=row["style"], seed=42, denoise_steps=30,
                    sigma=1, cfg=4, native_cfg=True, content_gain=1, style_gain=1, anchor_sha256=None,
                    output_sha256=digest, output_size=[row["width"], row["height"]],
                    content_sha256=sha(adapter.read_bytes()), style_sha256=row["style_sha256"])
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Receiver provenance mismatch: {path}")
    return digest


def collect(phase, finish=False):
    base = ROOT / phase
    rows = json.loads((base / "prepared.json").read_bytes())
    available = []
    for row in rows:
        path = ROOT / row["image"]
        if not path.is_file() or not path.with_suffix(".json").is_file():
            if finish:
                raise FileNotFoundError(path)
            continue
        row["image_sha256"] = receipt(path, row, phase)
        row["receipt_sha256"] = sha(path.with_suffix(".json").read_bytes())
        available.append(row)
    save_json(base / "rows.json", available)
    print(f"{phase}: {len(available)} verified of {len(rows)} prepared", flush=True)


def render_grid(experiment, sources, points, phase, prepare_only):
    is_main = phase == "main"
    fit_dir = RD / "fit" if is_main else (ROOT / phase).parent / "fit"
    use_r3 = not is_main and "/a3r2/" not in phase
    experiment.WORK = ROOT
    experiment.unpack = unpack
    old_rows = {}
    if is_main:
        old_rows = {(r["source"], r["tag"], r["style"]): r
                    for r in json.loads((RD / "render/rows.json").read_bytes())}
    registry = {r["id"]: r["bank_sha256"]
                for r in json.loads((experiment.RX / "manifest.json").read_bytes())["styles"]}
    rows = []
    for source in sources:
        for tag, target, _ in points:
            frame, reference, meta, training = load_point(fit_dir, source, tag)
            expected_magic = b"A3R3" if use_r3 else b"A3R2"
            bpp = codec.measured_bpp(frame, meta)
            if frame[:4] != expected_magic or bpp >= .24 or (not is_main and bpp > BUDGET):
                raise ValueError(f"Invalid format or budget at {source} {tag}")
            for row in experiment.prepare(phase, tag, source, STYLES, frame, reference):
                if row["max_abs_error"] != 0 or row["bpp"] != bpp:
                    raise ValueError(f"Measured stream mismatch at {source} {tag}")
                style = row["style"]
                reused = is_main and style in REUSE
                row.update(image=f"{phase}/out/{row['key']}/{style}.png",
                           receipt=f"{phase}/out/{row['key']}/{style}.json", reused=reused,
                           family="rd_k32768" if is_main else f"rd_k32768_{expected_magic.decode().lower()}_refit",
                           target_bpp=target, selected_step=training["selected_step"],
                           style_sha256=registry[style], content_frame_sha256=sha(frame),
                           content_frame_bytes=len(frame), content_envelope_bytes=5, style_request_bytes=6,
                           content_plus_request_bpp=(len(frame) + 6) * 8 / (row["width"] * row["height"]),
                           container=expected_magic.decode(), sampler_sigma=1., cfg=4.,
                           seed=42, denoise_steps=30, content_gain=1., style_gain=1.)
                if reused:
                    historical = old_rows[source, tag, style]
                    original = RD / historical["image"]
                    if (receipt(original, row, phase) != historical["image_sha256"]
                            or historical["stream_sha256"] != row["stream_sha256"]):
                        raise ValueError(f"Historical row mismatch at {original}")
                    destination = ROOT / row["image"]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original, destination)
                    shutil.copyfile(original.with_suffix(".json"), destination.with_suffix(".json"))
                rows.append(row)
    base = ROOT / phase
    save_json(base / "prepared.json", rows)
    collect(phase)
    if not prepare_only:
        experiment.render(phase, [row for row in rows if not row["reused"]])
        collect(phase, finish=True)
    print("prepared", Counter(row["reused"] for row in rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("main", "ablate", "refit-a3r2", "reframe", "collect"))
    parser.add_argument("--phase", choices=("main", "header-ablation/r020", "header-ablation/a3r2/r020"), default="main")
    parser.add_argument("--source", action="append", choices=codec.SOURCES)
    parser.add_argument("--point", action="append", choices=[point[0] for point in codec.POINTS])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args.phase)
        return
    sources, points = fit.selected(args)
    codec.initialize()
    if args.mode in ("ablate", "reframe"):
        reframe(sources, points)
    if args.mode == "reframe":
        return
    experiment = fit.experiment_module()
    if args.mode in ("ablate", "refit-a3r2"):
        use_r3 = args.mode == "ablate"
        phase = "header-ablation/r020" if use_r3 else "header-ablation/a3r2/r020"
        refit(experiment, sources, use_r3)
        render_grid(experiment, sources, codec.POINTS[:1], phase, args.prepare_only)
    else:
        render_grid(experiment, sources, points, "main", args.prepare_only)


if __name__ == "__main__":
    main()
