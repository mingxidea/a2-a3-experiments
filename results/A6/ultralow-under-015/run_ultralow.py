"""Run the A6 ``< 0.015 bpp`` ultralow-rate grid on top of the frozen A3 Stage-2 receiver.

Four installed-style budget tags are produced for every Kodak24 source and all ten
New-10 styles:

===========  =============  =========  ========  =============  ==================================
tag          target bpp     cap bytes  lambda    min nonzero    role
===========  =============  =========  ========  =============  ==================================
``R_text``   ~0.0020-0.0028 145        --        0              caption-only component ablation
``R005``     0.0050         245        3.50      32             headline extreme anchor
``R0075``    0.0075         368        2.20      100            slope filler 0.005 -> 0.010
``R010``     0.0100         491        1.50      200            payload parity with old R015
===========  =============  =========  ========  =============  ==================================

Cap bytes use ``floor(target * 393216 / 8)``, which reproduces the handoff's
245 / 368 / 491 / 737 B exactly.  The historical ``round(bpp*1000)*pixels//8000``
helper could not express ``0.0075`` (it would give 393 B instead of 368 B).

Step-size calibration (the A6 ``budget_checkpoint``)
----------------------------------------------------
For one training checkpoint the encoder step is bisected inside
``[scale/16, scale*16]`` for at most 24 rounds and the code keeps the **smallest
feasible step**, i.e. the frame with the largest installed byte count that still
fits the hard cap.  That spends the whole budget instead of rounding it down.
Every returned candidate must additionally satisfy
``nonzero_coefficients >= min_nonzero``; when even the largest reachable step
cannot put the required number of non-zero coefficients into the packet the point
fails loudly instead of silently degenerating into a caption-only packet (the A6
anti-degeneracy red line).

Modes
-----
``preflight``  verify pinned inputs, style banks and the A3R4 codec self-test
``fit``        Stage-2 fine-tune 80 steps, checkpoints at 40/60/80 (needs the GPU)
``prepare``    verify every fitted packet, wrap it in the A2 envelope, stage the receiver
``render``     Qwen-Image 30-step CFG-4 render of every prepared (source, tag, style)
``collect``    re-verify all receiver receipts
``audit``      write ``packet_audit_a3r4.csv`` from the fitted packets
``run``        preflight -> fit -> prepare -> render -> collect
"""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# Never leave __pycache__ inside the read-only historical result trees.
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ROOT = Path(__file__).resolve().parent
REPO = Path(os.environ.get("A6_REPO", "/root/repo"))
# VAA_CODE_ROOT must be a directory that carries both ``style_condition/`` and a
# ``runtime.json``; the git checkout has no runtime.json, so a frozen copy of the
# endpoint code tree is used (`input/sources` points at the pinned Kodak24 PNGs).
CODE_ROOT = Path(os.environ.get("VAA_CODE_ROOT", "/root/a6/code_root"))
NEW10 = Path(os.environ.get("A3_NEW10_ROOT", str(REPO / "results/A3/new10-pipeline")))
KODAK24 = Path(os.environ.get("A3_KODAK24_ROOT", str(REPO / "results/A3/kodak24-new10")))
WORK = Path(os.environ.get("A6_WORK", "/root/a6/work"))
LOWRATE = Path(os.environ.get("A6_LOWRATE_ROOT", "/root/cloud-storage/A3-kodak24-lowrate-20261205/results"))
PHASE = os.environ.get("A6_PHASE", "ultralow")

SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
SMOKE = ("kodim03", "kodim13", "kodim23")
PIXELS = 393216
STEPS = 80
CHECKPOINTS = (40, 60, 80)
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")

# tag -> (target_bpp or None, lambda_rate, min_nonzero)
POINTS = {
    "R_text": (None, 0.0, 0),
    "R005": (0.0050, 3.50, 32),
    "R0075": (0.0075, 2.20, 100),
    "R010": (0.0100, 1.50, 200),
}
TAGS = ("R_text", "R005", "R0075", "R010")
# The caption-only anchor has no nominal bpp; the handoff caps it at 145 B installed.
R_TEXT_CAP = 145

STATE = {}


def cap_bytes(tag):
    if tag == "R_text":
        return R_TEXT_CAP
    return int(math.floor(POINTS[tag][0] * PIXELS / 8))


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_bytes(data)
    pending.replace(path)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------ imports
def link():
    """Import the frozen A3 driver plus the A3R4 codec and rebind the pack/decode hooks."""
    os.environ.setdefault("VAA_CODE_ROOT", str(CODE_ROOT))
    os.environ.setdefault("A3_SOURCE_ROOT", str(LOWRATE / "reference"))
    os.environ.setdefault("A3_NEW10_ROOT", str(NEW10))
    sys.path.insert(0, str(CODE_ROOT))
    kodak = load_module(KODAK24 / "kodak24.py", "a6_kodak24_driver")
    a3r4 = load_module(ROOT / "codec_a3r4.py", "a6_codec_a3r4")
    kodak.codec.initialize()
    a3r4.initialize()
    # A3R4 drops into the historical Stage-2 loop without touching the trainer.
    kodak.codec.pack, kodak.codec.decode = a3r4.pack, a3r4.decode
    kodak.codec.measured_bpp = a3r4.measured_bpp
    kodak.fit.ROOT = WORK
    kodak.fit.checkpoint = checkpoint
    kodak.previous.ROOT = WORK
    experiment = kodak.fit.experiment_module()  # also puts the A2 receiver on sys.path
    STATE.update(kodak=kodak, a3r4=a3r4, experiment=experiment)
    return kodak, a3r4


# --------------------------------------------------------------------- calibration
def calibrate(kodak, meta, theta, first_scale, prior, index, tag):
    """Smallest feasible encoding step -> largest installed frame inside the cap."""
    cap = cap_bytes(tag)
    minimum = POINTS[tag][2]
    smallest, largest = first_scale / 16.0, first_scale * 16.0

    def measure(step):
        frame, expected = kodak.fit.encode(meta, theta, step, prior, index)
        # Count the symbols that actually landed in the rANS string so the encoder-side
        # accounting and the receiver-side accounting are the same integer vector.
        nonzero = int(np.count_nonzero(STATE["a3r4"].decode_codes(frame)))
        return frame, expected, nonzero

    frame, expected, nonzero = measure(largest)
    trace = [dict(scale=largest, installed_bytes=len(frame) + 11, nonzero=nonzero, feasible=True)]
    if len(frame) + 11 > cap:
        raise RuntimeError(f"{tag}: even step {largest:.6g} needs {len(frame) + 11} B > cap {cap} B")
    best = (largest, frame, expected, nonzero)
    frame, expected, nonzero = measure(smallest)
    trace.append(dict(scale=smallest, installed_bytes=len(frame) + 11, nonzero=nonzero,
                      feasible=len(frame) + 11 <= cap))
    if len(frame) + 11 <= cap:
        best = (smallest, frame, expected, nonzero)
    else:
        low, high = smallest, largest  # low infeasible, high feasible
        for _ in range(24):
            step = math.sqrt(low * high)
            frame, expected, nonzero = measure(step)
            feasible = len(frame) + 11 <= cap
            trace.append(dict(scale=step, installed_bytes=len(frame) + 11,
                              nonzero=nonzero, feasible=feasible))
            if feasible:
                high = step
                best = (step, frame, expected, nonzero)
            else:
                low = step
    step, frame, expected, nonzero = best
    if len(frame) + 11 > cap:
        raise RuntimeError(f"{tag}: calibrated frame {len(frame) + 11} B > cap {cap} B")
    if nonzero < minimum:
        raise RuntimeError(
            f"{tag} anti-degeneracy failure: best feasible packet has {nonzero} non-zero "
            f"coefficients < {minimum} at cap {cap} B (step {step:.6g})")
    return dict(frame=frame, expected=expected, scale=step, installed_bytes=len(frame) + 11,
                nonzero=nonzero, cap=cap, trace=trace)


def checkpoint(backend, z, emb, meta, theta, scale, prior, index, target, step):
    """A6 replacement for ``rd-k32768/fit.checkpoint``; keeps the historical return shape."""
    import torch

    kodak = STATE["kodak"]
    a3r4 = STATE["a3r4"]
    tag = STATE["tag"]
    outcome = calibrate(kodak, meta, theta, scale, prior, index, tag)
    frame, expected = outcome["frame"], outcome["expected"]
    _, decoded = a3r4.decode(frame)
    if not np.array_equal(decoded, expected):
        raise RuntimeError("A3R4 checkpoint rANS round-trip mismatch")
    shared = backend.model.unilora_theta_d
    rng = torch.Generator(device=index.device).manual_seed(1073)
    shared._parameters["default"] = torch.from_numpy(decoded).to(theta)
    try:
        noisy, timestep, velocity = backend.training_batch(z, rng)
        with torch.autocast("cuda", dtype=backend.dtype):
            cost = torch.nn.functional.mse_loss(backend.predict(noisy, timestep, emb), velocity)
    finally:
        shared._parameters["default"] = theta
    bpp = 8 * outcome["installed_bytes"] / (meta["source_width"] * meta["source_height"])
    raw_frame, _ = kodak.fit.encode(meta, theta, scale, prior, index)
    record = dict(step=step, target_error=abs(bpp - target), measured_bpp=bpp, loss_vel=float(cost),
                  learned_scale=scale, scale=outcome["scale"],
                  learned_scale_bpp=8 * (len(raw_frame) + 11) / (meta["source_width"] * meta["source_height"]),
                  installed_bytes=outcome["installed_bytes"], nonzero_coefficients=outcome["nonzero"],
                  min_nonzero=POINTS[tag][2], cap_bytes=outcome["cap"], probes=len(outcome["trace"]))
    return record, frame, expected


# --------------------------------------------------------------------------- inputs
def seeds(kodak, sources):
    experiment = STATE["experiment"]
    return [(source, meta, theta, packet)
            for source, meta, theta, packet in kodak.input_check(experiment, sources)]


def verify_style_banks(experiment, registry):
    problems = [r["id"] for r in registry["styles"]
                if not (experiment.RX / r["bank"]).is_file()
                or sha_file(experiment.RX / r["bank"]) != r["bank_sha256"]]
    if problems:
        raise ValueError(f"Pinned style banks mismatch: {problems}")
    return len(registry["styles"])


# ------------------------------------------------------------------------ preflight
def preflight(kodak, a3r4, sources, tags):
    experiment = STATE["experiment"]
    registry = json.loads((experiment.RX / "manifest.json").read_bytes())
    report = dict(
        codec_self_test=run_codec_self_test(),
        style_banks=verify_style_banks(experiment, registry),
        profile=a3r4.PROFILES[a3r4.PROFILE_ID],
        tags={tag: dict(target_bpp=POINTS[tag][0], lambda_rate=POINTS[tag][1],
                        min_nonzero=POINTS[tag][2], cap_bytes=cap_bytes(tag)) for tag in tags},
        sources=[])
    for source, meta, theta, packet in seeds(kodak, sources):
        report["sources"].append(dict(
            source=source, packet=packet.name, packet_sha256=sha_file(packet),
            png_sha256=sha_file(Path(os.environ["A3_SOURCE_ROOT"]) / f"{source}.png"),
            geometry=[meta["width"], meta["height"]], size=meta["size"], rank=meta["rank"],
            bits=meta["bits"], shared_model=meta["shared_model"],
            caption_bytes=len(meta["caption"].encode()), theta_sha256=sha(theta.astype("<f4").tobytes())))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def run_codec_self_test():
    import subprocess
    result = subprocess.run([sys.executable, "-B", str(ROOT / "codec_a3r4.py"), "--self-test"],
                            capture_output=True, cwd=ROOT)
    if result.returncode:
        raise RuntimeError(f"A3R4 self-test failed: {result.stderr.decode(errors='replace')}")
    return True


# ------------------------------------------------------------------------------ fit
def fit_points(kodak, a3r4, sources, tags):
    import torch
    import receiver
    from types import SimpleNamespace

    experiment = STATE["experiment"]
    seed_rows = {source: (meta, theta, packet) for source, meta, theta, packet in seeds(kodak, sources)}

    # R_text needs no training: emit the caption-only packet directly.
    for source in sources:
        folder = WORK / "fit" / f"{source}-R_text"
        if (folder / "content.bin").is_file() and (folder / "training.json").is_file():
            verify_text_point(a3r4, source)
            continue
        meta = dict(seed_rows[source][0], bits=32)
        frame = a3r4.pack_text(meta)
        reference = a3r4.decode(frame)[1]
        if int(np.count_nonzero(reference)):
            raise RuntimeError("R_text packet decoded to a non-zero vector")
        bpp = a3r4.measured_bpp(frame, meta)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "reference.npy", reference.astype("<f4"))
        save_json(folder / "training.json", dict(
            source=source, tag="R_text", k=a3r4.K, target=None, lambda_rate=0.0, steps=0,
            selected_step=0, measured_bpp=bpp, installed_bytes=len(frame) + 11,
            cap_bytes=cap_bytes("R_text"), nonzero_coefficients=0, min_nonzero=0, offset=0,
            scale=0.0, caption_bytes=len(meta["caption"].encode("utf-8")),
            initial_packet=str(seed_rows[source][2]),
            initial_theta_sha256=sha(seed_rows[source][1].astype("<f4").tobytes()),
            note="Zero content vector; the caption alone drives the frozen style receiver."))
        atomic_write(folder / "content.bin", frame)
        verify_text_point(a3r4, source)
        print(f"{source} R_text frame={len(frame)} B installed={len(frame) + 11} bpp={bpp:.8f}", flush=True)

    pending = {}
    for source in sources:
        for tag in tags:
            if tag == "R_text":
                continue
            folder = WORK / "fit" / f"{source}-{tag}"
            if (folder / "content.bin").is_file() and (folder / "training.json").is_file():
                verify_content_point(a3r4, source, tag)
            else:
                pending.setdefault(source, []).append(tag)
    if not pending:
        print("all content packets already fitted", flush=True)
        return

    runtime = SimpleNamespace(model=experiment.CLOUD / "vaa-r5/models/Qwen-Image",
                              upstream=experiment.CLOUD / "vaa-r5/src/upstream",
                              vaa=experiment.CLOUD / "omni22-cfg-trial-20261120/runtime")
    receiver.native.gpu_identity(runtime)
    backend = receiver.native.AnchorQwen(runtime)
    embeds = backend.embed([seed_rows[source][0]["caption"] for source in pending])
    torch.manual_seed(42)
    (rank, projection_seed), = {(meta["rank"], meta["projection_seed"]) for meta, _, _ in seed_rows.values()}
    backend.inject(rank, a3r4.K, projection_seed)
    backend.model.enable_gradient_checkpointing()
    for source, points in pending.items():
        meta, seedvec, packet = seed_rows[source]
        backend.model.to("cpu")
        receiver.native.codec.clear_memory()
        row = dict(image=str(Path(os.environ["A3_SOURCE_ROOT"]) / f"{source}.png"), caption=meta["caption"])
        latent = backend.latents(row, meta["width"], meta["height"], 42)
        backend.model.to("cuda").train()
        embedding = [value.cuda() for value in embeds[meta["caption"]]]
        for tag in points:
            _, weight, _ = POINTS[tag]
            cap = cap_bytes(tag)
            bpp_cap = 8 * cap / PIXELS
            STATE["tag"] = tag
            kodak.previous.BUDGET = bpp_cap
            kodak.codec.RATE_CEILING = float(np.nextafter(bpp_cap, np.inf))
            started = time.time()
            kodak.fit.train_point(backend, latent, embedding, source, meta, seedvec, packet, tag,
                                  bpp_cap, weight)
            verify_content_point(a3r4, source, tag)
            print(f"{source} {tag} fitted in {time.time() - started:.1f}s", flush=True)


def training_record(source, tag):
    return json.loads((WORK / "fit" / f"{source}-{tag}" / "training.json").read_bytes())


def verify_text_point(a3r4, source):
    folder = WORK / "fit" / f"{source}-R_text"
    frame = (folder / "content.bin").read_bytes()
    reference = np.load(folder / "reference.npy", allow_pickle=False)
    meta, decoded = a3r4.decode(frame)
    record = training_record(source, "R_text")
    part = a3r4.segments(frame)
    problems = []
    if meta["offset"] != 0 or meta["scale"] != 0.0:
        problems.append("offset/scale")
    if part["rans_payload_bytes"] != 0 or part["cdf_bytes"] != 0:
        problems.append("content bytes present")
    if decoded.any() or not np.array_equal(decoded, reference):
        problems.append("non-zero reference")
    if len(frame) + 11 > record["cap_bytes"]:
        problems.append("budget")
    if record["min_nonzero"] != 0 or record["steps"] != 0:
        problems.append("training protocol")
    if problems:
        raise ValueError(f"Invalid R_text packet for {source}: {problems}")
    return frame, reference, meta


def verify_content_point(a3r4, source, tag, strict=True):
    folder = WORK / "fit" / f"{source}-{tag}"
    frame = (folder / "content.bin").read_bytes()
    reference = np.load(folder / "reference.npy", allow_pickle=False)
    meta, decoded = a3r4.decode(frame)
    record = training_record(source, tag)
    _, weight, minimum = POINTS[tag]
    cap = cap_bytes(tag)
    part = a3r4.segments(frame)
    winner = next((c for c in record["candidates"] if c["step"] == record["selected_step"]), None)
    problems = []
    if winner is None:
        problems.append("selected checkpoint missing")
        winner = dict(step=0, scale=float("nan"), nonzero_coefficients=-1)
    if record.get("tag") != tag or record.get("lambda_rate") != weight:
        problems.append("training protocol")
    if abs(record.get("target", -1) - 8 * cap / PIXELS) > 1e-15:
        problems.append("target mismatch")
    if record.get("steps") != STEPS or sorted(c["step"] for c in record["candidates"]) != list(CHECKPOINTS):
        problems.append("checkpoints")
    if not np.array_equal(decoded, reference):
        problems.append("reference mismatch")
    if len(frame) + 11 > cap:
        problems.append(f"budget {len(frame) + 11} > {cap}")
    if part["rans_payload_bytes"] <= 0 or part["offset"] > -1:
        problems.append("empty content payload")
    codes = a3r4.decode_codes(frame)
    nonzero = int(np.count_nonzero(codes))
    if nonzero < minimum:
        problems.append(f"nonzero {nonzero} < {minimum}")
    if winner.get("nonzero_coefficients") not in (None, nonzero):
        problems.append("nonzero accounting")
    if strict and problems:
        raise ValueError(f"Invalid {tag} packet for {source}: {problems}")
    return dict(frame=frame, reference=reference, meta=meta, decoded=decoded, record=record,
                winner=winner, part=part, nonzero=nonzero, codes=codes, problems=problems)


# -------------------------------------------------------------------------- prepare
def prepare(kodak, a3r4, sources, tags, phase):
    experiment = STATE["experiment"]
    experiment.WORK = WORK
    experiment.unpack = lambda frame: a3r4.decode(frame)
    experiment.ROOT = WORK
    registry = json.loads((experiment.RX / "manifest.json").read_bytes())
    registry_map = {r["id"]: r["bank_sha256"] for r in registry["styles"]}
    base = WORK / phase
    base.mkdir(parents=True, exist_ok=True)
    plan_path = base / "prepared.json"
    if plan_path.is_file():
        archived = json.loads(plan_path.read_bytes())
        grid = {(r["source"], r["tag"], r["style"]) for r in archived}
        expected = {(s, t, st) for s in sources for t in tags for st in STYLES}
        if grid != expected:
            raise ValueError(f"Existing prepared plan has a different grid: {len(grid)} vs {len(expected)}")
        for row in archived:
            stream = WORK / row["stream"]
            if not stream.is_file() or sha_file(stream) != row["stream_sha256"]:
                raise ValueError(f"Stale prepared wire stream: {row['stream']}")
        collect(kodak, phase, finish=False, prepared=archived)
        return archived

    rows = []
    for source in sources:
        for tag in tags:
            if tag == "R_text":
                frame, reference, _ = verify_text_point(a3r4, source)
                record = training_record(source, "R_text")
                selected, learning = 0, None
                nonzero = 0
            else:
                checked = verify_content_point(a3r4, source, tag)
                frame, reference = checked["frame"], checked["reference"]
                record, winner = checked["record"], checked["winner"]
                selected, learning = winner["step"], winner["loss_vel"]
                nonzero = checked["nonzero"]
            for row in experiment.prepare(phase, tag, source, STYLES, frame, reference):
                if row["max_abs_error"] != 0:
                    raise ValueError(f"Wire decode mismatch at {source} {tag} {row['style']}")
                cap = cap_bytes(tag)
                if cap is not None and row["installed_bytes"] > cap:
                    raise ValueError(f"Wire budget overrun at {source} {tag}: {row['installed_bytes']} > {cap}")
                style = row["style"]
                path = f"{phase}/out/{row['key']}/{style}.png"
                stream_path = WORK / row["stream"]
                cold_path = stream_path.with_name(style + ".first-use.bin")
                if not cold_path.is_file():
                    raise ValueError(f"Missing first-use stream: {cold_path}")
                cold = cold_path.read_bytes()
                if len(cold) <= row["installed_bytes"]:
                    raise ValueError(f"First-use stream not larger than installed: {cold_path}")
                row.update(image=path, receipt=Path(path).with_suffix(".json").as_posix(), reused=False,
                           packet_format="A3R4", container="A3R4", receiver_exact=True,
                           family="a6_ultralow_a3r4", installed_bpp=row["bpp"],
                           first_use_stream=cold_path.relative_to(WORK).as_posix(),
                           first_use_bytes=len(cold),
                           first_use_bpp=8 * len(cold) / (row["width"] * row["height"]),
                           first_use_stream_sha256=sha(cold),
                           target_bpp=POINTS[tag][0], budget_cap_bytes=cap,
                           lambda_rate=POINTS[tag][1], min_nonzero=POINTS[tag][2],
                           nonzero_coefficients=nonzero, selected_step=selected,
                           selected_loss_vel=learning, source_pixels=PIXELS,
                           content_frame_bytes=len(frame), content_frame_sha256=sha(frame),
                           style_sha256=registry_map[style], content_envelope_bytes=5,
                           style_request_bytes=6, sampler_sigma=1, cfg=4, seed=42,
                           denoise_steps=30, content_gain=1, style_gain=1,
                           offset=a3r4.segments(frame)["offset"])
                rows.append(row)
    save_json(plan_path, sorted(rows, key=lambda r: (r["source"], r["tag"], r["style"])))
    collect(kodak, phase, finish=False)
    return rows


# --------------------------------------------------------------------------- render
def render(kodak, phase):
    experiment = STATE["experiment"]
    experiment.WORK = WORK
    experiment.unpack = lambda frame: a3r4_decode(frame)
    rows = json.loads((WORK / phase / "prepared.json").read_bytes())
    import receiver
    generate = receiver.generate
    try:
        experiment.render(phase, rows)
    finally:
        receiver.generate = generate
    collect(kodak, phase)


def a3r4_decode(frame):
    return STATE["a3r4"].decode(frame)


def collect(kodak, phase, finish=True, prepared=None):
    """Verify image receipts as in A3 and recover A6 offsets from the frozen frames."""
    base = WORK / phase
    rows = prepared if prepared is not None else json.loads((base / "prepared.json").read_bytes())
    available, frames = [], {}
    for row in rows:
        key = f"{row['source']}-{row['tag']}"
        if row["key"] != key:
            raise ValueError(f"Inconsistent packet identity: {key}")
        if key not in frames:
            frame = (WORK / "fit" / key / "content.bin").read_bytes()
            metadata, _ = STATE["a3r4"].decode(frame)
            frames[key] = (sha(frame), metadata["offset"])
        digest, offset = frames[key]
        if row["content_frame_sha256"] != digest:
            raise ValueError(f"Content frame differs from prepared SHA-256: {key}")
        row["offset"] = offset
        image = WORK / row["image"]
        receipt = image.with_suffix(".json")
        if not image.is_file() or not receipt.is_file():
            if finish:
                raise FileNotFoundError(image)
            continue
        row["image_sha256"] = kodak.previous.receipt(image, row, phase)
        row["receipt_sha256"] = sha_file(receipt)
        available.append(row)
    save_json(base / "rows.json", available)
    print(f"{phase}: {len(available)} verified of {len(rows)} prepared", flush=True)


# ---------------------------------------------------------------------------- audit
def audit(kodak, a3r4, sources, tags, phase, output):
    rows = json.loads((WORK / phase / "rows.json").read_bytes())
    index = {(r["source"], r["tag"], r["style"]): r for r in rows}
    records = []
    for source in sources:
        for tag in tags:
            if tag == "R_text":
                frame, reference, meta = verify_text_point(a3r4, source)
                record = training_record(source, "R_text")
                nonzero, scale, loss = 0, 0.0, None
            else:
                checked = verify_content_point(a3r4, source, tag)
                frame, reference, meta = checked["frame"], checked["reference"], checked["meta"]
                record, winner = checked["record"], checked["winner"]
                nonzero, scale, loss = checked["nonzero"], winner["scale"], winner["loss_vel"]
            part = a3r4.segments(frame)
            _, decoded = a3r4.decode(frame)
            sample = index[(source, tag, STYLES[0])]
            caption = meta["caption"]
            records.append(dict(
                source=source, tag=tag, target_bpp=POINTS[tag][0], lambda_rate=POINTS[tag][1],
                min_nonzero=POINTS[tag][2], budget_cap_bytes=cap_bytes(tag),
                frame_bytes=part["frame_bytes"], installed_bytes=part["installed_bytes"],
                installed_bpp=a3r4.measured_bpp(frame, meta),
                first_use_bytes=sample["first_use_bytes"], first_use_bpp=sample["first_use_bpp"],
                header_bytes=part["header_bytes"], caption_bytes=part["caption_bytes"],
                caption_raw_bytes=len(caption.encode("utf-8")),
                caption_deflated=int((part["flags"] & 1) == 1),
                cdf_bytes=part["cdf_bytes"], rans_payload_bytes=part["rans_payload_bytes"],
                crc32_bytes=part["crc32_bytes"], scale=part["scale"], offset=part["offset"],
                nonzero_coefficients=nonzero, selected_step=record["selected_step"], loss_vel=loss,
                max_abs_error=float(np.max(np.abs(decoded.astype("float64")
                                                  - reference.astype("float64")))),
                caption_lossless=int(a3r4.decode(frame)[0]["caption"] == caption),
                a3r4_sha256=sha(frame),
                packet_path=f"fit/{source}-{tag}/content.bin"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"wrote {len(records)} audited packets to {output}", flush=True)
    return records


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", default="run",
                        choices=("preflight", "fit", "prepare", "render", "collect", "audit", "run"))
    parser.add_argument("--source", action="append", choices=SOURCES)
    parser.add_argument("--tag", action="append", choices=TAGS)
    parser.add_argument("--phase", default=PHASE)
    parser.add_argument("--audit-output", type=Path, default=ROOT / "packet_audit_a3r4.csv")
    args = parser.parse_args()
    sources = tuple(source for source in SOURCES if not args.source or source in args.source)
    tags = tuple(tag for tag in TAGS if not args.tag or tag in args.tag)
    WORK.mkdir(parents=True, exist_ok=True)
    kodak, a3r4 = link()

    if args.mode == "preflight":
        preflight(kodak, a3r4, sources, tags)
    elif args.mode == "fit":
        with (WORK / ".fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fit_points(kodak, a3r4, sources, tags)
    elif args.mode == "prepare":
        prepare(kodak, a3r4, sources, tags, args.phase)
    elif args.mode == "render":
        render(kodak, args.phase)
    elif args.mode == "collect":
        collect(kodak, args.phase)
    elif args.mode == "audit":
        audit(kodak, a3r4, sources, tags, args.phase, args.audit_output)
    else:
        preflight(kodak, a3r4, sources, tags)
        with (WORK / ".fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fit_points(kodak, a3r4, sources, tags)
        prepare(kodak, a3r4, sources, tags, args.phase)
        render(kodak, args.phase)
        collect(kodak, args.phase)


if __name__ == "__main__":
    main()
