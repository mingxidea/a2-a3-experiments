"""Render a locked A7 schedule across the Stage 1 pilot, from physical wire packets."""
import argparse
import csv
from dataclasses import asdict
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

sys.dont_write_bytecode = True
from packets import require, sha, verified_stream
from sampler import SCHEMES, dynamic_layers, sample

SOURCES = ("kodim03", "kodim13", "kodim23")
STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
TAGS = ("R_text", "R015", "R055", "R120", "R220")


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def readcsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_bytes(rows):
    buf = StringIO()
    writer = csv.DictWriter(buf, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def roster(args, registry_sources):
    result = {}
    for root, sub, tags in ((args.lowrate, "render", ("R015", "R220")),
                            (args.new10, "stage-1a", ("R055", "R120"))):
        for r in json.loads((root / sub / "prepared.json").read_bytes()):
            if r["source"] in SOURCES and r["tag"] in tags and r["style"] in STYLES:
                result[r["source"], r["tag"], r["style"]] = root, r
    audit = args.inputs / "audit/packets"
    frames = {(r["source"], r["tag"]): r for r in readcsv(audit / "content_packets_96.csv")}
    for r in readcsv(audit / "wire_stream_pairs_960.csv"):
        s, t, st = (r[k] for k in ("source", "tag", "style"))
        if s not in SOURCES or t != "R_text" or st not in STYLES:
            continue
        frame = frames[s,t]
        key = f"{s}-{t}"
        row = dict(source=s, tag=t, style=st, key=key, stream=f"wire/{key}/{st}.installed.bin",
                   reference_npy=f"assets/fit/{key}/reference.npy", stream_sha256=r["installed_sha256"],
                   first_use_stream_sha256=r["first_use_sha256"], content_frame_sha256=r["content_frame_sha256"],
                   style_sha256=r["style_bank_sha256"], theta_sha256=frame["reference_vector_sha256"],
                   caption=registry_sources[s]["caption"], installed_bytes=int(r["installed_bytes"]),
                   first_use_bytes=int(r["first_use_bytes"]), first_use_bpp=float(r["first_use_bpp"]),
                   bpp=float(r["installed_bpp"]))
        result[s,t,st] = args.inputs, row
    require(len(result) == 60, f"Expected all 60 pilot inputs, found {len(result)}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cloud = Path("/root/cloud-storage")
    p.add_argument("--inputs", type=Path, default=Path("/root/a7/inputs"))
    p.add_argument("--lowrate", type=Path, default=cloud / "A3-kodak24-lowrate-20261205/results")
    p.add_argument("--new10", type=Path, default=cloud / "A3-kodak24-new10-20261203")
    p.add_argument("--a2", type=Path, default=cloud / "A2-kodak24")
    p.add_argument("--out", type=Path, default=Path("/root/a7/stage1_pilot"))
    p.add_argument("--scheme", choices=SCHEMES, default="S0_baseline")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    scheme = args.scheme
    archive_dirs = [args.inputs, args.lowrate, args.new10, args.a2]
    require(all(not args.out.resolve().is_relative_to(d.resolve()) for d in archive_dirs), "Output in archive")
    if scheme != "S0_baseline" and not args.verify_only:
        gate = json.loads((args.out / "s0_equivalence.json").read_bytes())
        manifest = args.out / "S0_baseline/manifest.csv"
        require(gate.get("passed") is True and gate.get("rows") == 60
                and gate.get("manifest_sha256") == sha(manifest.read_bytes()), "S0 equivalence required")
    sys.path.extend([str(args.inputs), str(args.a2)])
    import codec_a3r4 as codec
    import wire
    codec.initialize()
    rx = args.a2 / "received"
    registry = json.loads((rx / "manifest.json").read_bytes())
    sources = {r["id"]: r for r in registry["sources"]}
    styles = {r["id"]: r for r in registry["styles"]}
    content, banks, audits = {}, {}, {}
    for (s,t,st), (root,row) in sorted(roster(args, sources).items()):
        adapter, bank, info = verified_stream(codec, wire, styles, rx, root, row)
        meta = adapter[0]
        require((meta["caption"],meta["width"],meta["height"]) ==
                (sources[s]["caption"],sources[s]["width"],sources[s]["height"]), f"Source identity: {s}")
        if (s,t) in content:
            require(content[s,t][1].tobytes() == adapter[1].tobytes(), f"Conflicting vectors: {s}-{t}")
        content[s,t] = adapter
        banks[st] = bank
        audits[s,t,st] = info
    audit_rows = [dict(source=s,tag=t,style=st,**a) for (s,t,st),a in audits.items()]
    atomic(args.out / "wire_audit.csv", csv_bytes(audit_rows))
    print(f"Verified {len(audit_rows)} installed/first-use stream pairs.", flush=True)
    if args.verify_only:
        return

    import receiver
    from style_condition.kodak24_receive import read_styles
    native = receiver.native
    runtime = SimpleNamespace(model=Path(os.getenv("VAA_MODEL", cloud / "vaa-r5/models/Qwen-Image")),
                              upstream=Path(os.getenv("VAA_UPSTREAM", cloud / "vaa-r5/src/upstream")),
                              vaa=Path(os.getenv("VAA_RUNTIME", cloud / "omni22-cfg-trial-20261120/runtime")))
    runtime_id = native.gpu_identity(runtime)
    torch = native.codec.torch
    descriptions = read_styles(rx / "style_prompts.json")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    backend = native.AnchorQwen(runtime)
    prompts = {(s,t,st): f"{descriptions[st]} {sources[s]['caption']}" for s,t,st in audits}
    with torch.inference_mode():
        embed = backend.embed(sorted({"", *prompts.values(), *(sources[s]["caption"] for s in SOURCES)}))
        cf = receiver.extract_factors(backend, content)
        sf = receiver.extract_factors(backend, {st:receiver.read_adapter(path,styles[st]["bank_sha256"])
                                               for st,path in banks.items()})
        backend.vae.to("cuda")
        if getattr(backend.model, "is_cache_enabled", False):
            backend.model.disable_cache()
        rows = []
        code_digest = {p:sha(Path(__file__).with_name(p).read_bytes()) for p in ("pilot.py","packets.py","sampler.py")}
        schedule = SCHEMES[scheme]
        for (s,t,st),audit in audits.items():
            meta = content[s,t][0]
            image = args.out / scheme / f"{s}-{t}/{st}.png"
            receipt = image.with_suffix(".json")
            cfg = dict(width=meta["width"],height=meta["height"],seed=42,denoise_steps=30,sigma=1,cfg=4,native_cfg=True)
            record = dict(source=s,tag=t,style=st,scheme=scheme,**audit,**cfg,runtime=runtime_id,
                          schedule=asdict(schedule),caption=sources[s]["caption"],positive_prompt=prompts[s,t,st],
                          negative_prompt="",code_sha256=code_digest)
            old = json.loads(receipt.read_bytes()) if receipt.exists() else {}
            same_config = all(old.get(k) == v for k,v in json.loads(json.dumps(record)).items())
            if not (same_config and image.exists() and old.get("output_sha256") == sha(image.read_bytes())):
                with dynamic_layers(backend.model, cf[s,t], sf[st]) as state:
                    z, trace = sample(backend,cfg["width"],cfg["height"],schedule,state,
                                      embed[record["caption"]],embed[record["positive_prompt"]],embed[""])
                buf = BytesIO()
                backend.render(z,cfg).save(buf,format="PNG")
                blob = buf.getvalue()
                atomic(image,blob)
                atomic(receipt,json.dumps(dict(**record,**trace,output_sha256=sha(blob)),indent=2).encode())
            reference = args.lowrate / f"reference/{s}.png"
            require(reference.is_file(), f"Missing {reference}")
            rows.append(dict(id=f"{scheme}-{s}-{t}-{st}", source=s,tag=t,style=st,scheme=scheme,
                             reference=str(reference.resolve()),image=str(image.resolve()),receipt=str(receipt.resolve()),
                             installed_bpp=audit["installed_bpp"],first_use_bpp=audit["first_use_bpp"]))
            print(f"{len(rows)}/60 {image}",flush=True)
        atomic(args.out / scheme / "manifest.csv",csv_bytes(rows))


if __name__ == "__main__":
    main()
