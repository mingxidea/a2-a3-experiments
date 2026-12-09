"""Conditionally refit four A3 rates from frozen Stage-1 Q8 packets using high-noise FM training."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "receiver"))
from pilot import SOURCES, STYLES, atomic
from packets import require, sha, verified_stream

ARMS = {"T1_beta25_80s": (80, .001), "T2_beta25_relaxed": (120, .0025)}
RATES = {"R015": (.015, 1.), "R055": (.055, .30), "R120": (.120, .044), "R220": (.220, .006)}
FIT_SHA = "e92da59a5f5e38419c8cdb66aea9610616f8444439bd8ceb788bc2c0c2c8276a"


def beta_batch(z, rng):
    import torch
    noise = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=rng)
    u = torch.rand((1, 1, 1), device=z.device, dtype=torch.float32, generator=rng)
    t = u.clamp_min(1.e-7).pow(1 / 2.5).clamp(1.e-4, 1 - 1.e-4)
    return ((1 - t) * z + t * noise).to(z.dtype), t.flatten(), (noise - z).float()


def one_step(backend, z, emb, vector):
    import torch
    import torch.nn.functional as F
    shared = backend.model.unilora_theta_d
    theta = shared["default"]
    shared._parameters["default"] = torch.from_numpy(vector).to(theta)
    training = backend.model.training
    backend.model.eval()
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=backend.dtype):
            noise = torch.randn(z.shape, generator=torch.Generator(device=z.device).manual_seed(1073),
                                device=z.device, dtype=z.dtype)
            pred = noise.float() - backend.predict(noise, torch.ones(1,device=z.device), emb)
            truth = z.float()
            mse = F.mse_loss(pred,truth).item()
            cosine = F.cosine_similarity(pred.flatten(),truth.flatten(),dim=0).item()
            return dict(t=1., noise_seed=1073, mse=mse, cosine_similarity=cosine)
    finally:
        shared._parameters["default"] = theta
        backend.model.train(training)


def load_fit(root, dest, arm):
    raw = (root / "fit.py").read_bytes()
    require(sha(raw) == FIT_SHA, "Unexpected frozen A3 fit.py")
    source = raw.decode()
    anchor = '"params": [theta], "lr": .001'
    require(source.count(anchor) == 1, "Frozen content optimizer site changed")
    steps, rate = ARMS[arm]
    source = source.replace(anchor, f'"params": [theta], "lr": {rate}')
    path = dest / "fit_snapshot.py"
    atomic(path,source.encode())
    spec = importlib.util.spec_from_file_location("a7_fit_snapshot", path)
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    fit.ROOT, fit.STEPS = dest, steps
    # Same relative checkpoint positions as T1 (50%, 75%, 100%).
    fit.CHECKPOINTS = (steps//2, 3*steps//4, steps)
    return fit


def emit_wire(root, s, tag, frame, decoded, meta, registry, rx, codec, wire):
    key = f"{s}-{tag}"
    rows = []
    for style in STYLES:
        bank = (rx / registry[style]["bank"]).read_bytes()
        request = wire.frame(3,bytes([wire.STYLES.index(style)]))
        body = wire.frame(1,frame)
        warm, cold = body + request, body + wire.frame(2,bank) + request
        rel = Path("streams") / key
        for suffix, blob in (("installed",warm),("first-use",cold)):
            atomic(root/rel/f"{style}.{suffix}.bin",blob)
        row = dict(source=s, tag=tag, style=style, key=key, caption=meta["caption"],
                   stream=str(rel/f"{style}.installed.bin"), stream_sha256=sha(warm),
                   first_use_stream=str(rel/f"{style}.first-use.bin"), first_use_stream_sha256=sha(cold),
                   first_use_bytes=len(cold), installed_bytes=len(warm), bpp=len(warm)*8/393216,
                   first_use_bpp=len(cold)*8/393216, style_sha256=sha(bank),
                   content_frame_sha256=sha(frame), theta_sha256=sha(decoded.astype("<f4").tobytes()))
        _,_,info = verified_stream(codec,wire,registry,rx,root,row)
        rows.append({**row,**info})
    return rows


def run(a, dest):
    import numpy as np
    import torch

    cloud = a.cloud
    a2 = cloud / "A2-kodak24"
    rd = cloud / "A3-rd-k32768-20261202"
    review = cloud / "A3-review-20261202"
    new10 = cloud / "A3-kodak24-new10-20261203"
    reference = cloud / "A3-kodak24-lowrate-20261205/results/reference"
    sys.path[:0] = list(map(str,[a.inputs,rd,review,a2]))
    os.environ.setdefault("VAA_CODE_ROOT", str(cloud / "kodak-style-routes-20261127/full24_baseline"))
    import codec_a3r4 as codec
    import run_ultralow as a6
    import receiver
    import wire

    fit = load_fit(rd,dest,a.arm)
    fit.REVIEW = review
    codec.initialize()
    fit.codec.initialize()
    fit.codec.pack, fit.codec.decode, fit.codec.measured_bpp = codec.pack, codec.decode, codec.measured_bpp
    a6.POINTS = {tag:(target,weight,a6.POINTS.get(tag,(0,0,0))[2]) for tag,(target,weight) in RATES.items()}
    a6.STATE.update(kodak=SimpleNamespace(fit=fit), a3r4=codec)
    # A3R4 accepts integer coefficients in [-127,127]. Bound the smallest
    # candidate scale probed by A6's (scale/16, scale*16) calibration.
    @torch.no_grad()
    def checkpoint(backend,z,emb,meta,theta,scale,prior,index,target,step):
        original = a6.calibrate
        def bounded(kodak,meta,theta,first_scale,prior,index,tag):
            first_scale = max(first_scale, 16*float(theta.abs().max())/127)
            return original(kodak,meta,theta,first_scale,prior,index,tag)
        a6.calibrate = bounded
        try:
            return a6.checkpoint(backend,z,emb,meta,theta,scale,prior,index,target,step)
        finally:
            a6.calibrate = original
    fit.checkpoint = checkpoint

    rx = a2 / "received"
    registry = {r["id"]:r for r in json.loads((rx/"manifest.json").read_bytes())["styles"]}
    pins = json.loads((new10/"input-sha256.json").read_bytes())
    seeds = {}
    for s in SOURCES:
        path = rx/"content"/(s+".vup")
        require(sha(path.read_bytes()) == pins[s]["vup"]
                and sha((reference/(s+".png")).read_bytes()) == pins[s]["png"], f"Seed mismatch {s}")
        meta, vec, _ = receiver.packet.read_packet(path)
        require((meta["rank"], meta["bits"], meta["size"], meta["projection_seed"]) == (1,8,32768,0),
                f"Seed profile {s}")
        seeds[s] = meta, vec, path
    runtime = SimpleNamespace(model=cloud/"vaa-r5/models/Qwen-Image",upstream=cloud/"vaa-r5/src/upstream",
                              vaa=cloud/"omni22-cfg-trial-20261120/runtime")
    identity = receiver.native.gpu_identity(runtime)
    backend = receiver.native.AnchorQwen(runtime)
    backend.training_batch = beta_batch
    embeds = backend.embed([v[0]["caption"] for v in seeds.values()])
    torch.manual_seed(42)
    backend.inject(1,32768,0)
    backend.model.enable_gradient_checkpointing()
    prepared = []
    for s,(meta,vec,seed) in seeds.items():
        backend.model.to("cpu")
        receiver.native.codec.clear_memory()
        z = backend.latents(dict(image=str(reference/(s+".png")),caption=meta["caption"]),meta["width"],meta["height"],42)
        backend.model.to("cuda").train()
        emb = [v.cuda() for v in embeds[meta["caption"]]]
        for tag,(target,weight) in RATES.items():
            a6.STATE["tag"] = tag
            cap = a6.cap_bytes(tag)
            budget = cap*8/393216
            fit.codec.RATE_CEILING = float(np.nextafter(budget,np.inf))
            fit.train_point(backend,z,emb,s,meta,vec,seed,tag,budget,weight)
            directory = dest/"fit"/f"{s}-{tag}"
            payload = (directory/"content.bin").read_bytes()
            md, decoded = codec.decode(payload)
            original = np.load(directory/"reference.npy",allow_pickle=False)
            require(np.array_equal(decoded,original) and len(payload)+11<=cap and md["caption"]==meta["caption"],
                    f"Decode or wire cap failed for {s}-{tag}")
            detail = json.loads((directory/"training.json").read_bytes())
            require(detail["steps"]==ARMS[a.arm][0] and detail["lambda_rate"]==weight and
                    detail["initial_packet_sha256"]==pins[s]["vup"],"Stale training record")
            diagnostic = one_step(backend,z,emb,decoded)
            audit = dict(arm=a.arm,steps=fit.STEPS,theta_lr=ARMS[a.arm][1],runtime=identity,
                         onestep_z0_diagnostic=diagnostic,max_abs_error=0,installed_bytes=len(payload)+11,
                         cap_bytes=cap,content_sha256=sha(payload),source_fit_sha256=FIT_SHA)
            atomic(directory/"verification.json",json.dumps(audit,indent=2,allow_nan=False).encode())
            prepared.extend(emit_wire(dest,s,tag,payload,decoded,md,registry,rx,codec,wire))
    atomic(dest/"prepared.json",json.dumps(prepared,indent=2).encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--cloud", type=Path, default=Path("/root/cloud-storage"))
    p.add_argument("--inputs", type=Path, default=Path("/root/a7/inputs"))
    p.add_argument("--gate", type=Path, default=Path("/root/a7/stage1_pilot/stage1_gate_comparison.json"))
    p.add_argument("--out", type=Path, default=Path("/root/a7/stage2"))
    a = p.parse_args()
    gate = json.loads(a.gate.read_bytes())
    require(gate["next_stage"] == 2 and gate["rows"] == 360 and gate.get("selected") is None
            and len(gate["schemes"]) == 5 and all(r["passed"] is False for r in gate["schemes"].values()),
            "Stage 2 requires a completed negative Stage 1 gate")
    dest = (a.out/a.arm).resolve()
    require(not any(dest.is_relative_to(r.resolve()) for r in (a.cloud,a.inputs)), "Output in historical archive")
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".fit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a,dest)


if __name__ == "__main__":
    main()
