"""Lock the measured pilot winner and run the full 24-source x 10-style x 12-rate panel."""
import argparse
from dataclasses import asdict
import fcntl
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"receiver"), str(HERE.parent/"stage2")]
import audit_archive as archive
from packets import require, sha, verified_stream
from pilot import atomic, csv_bytes
from sampler import SCHEMES, dynamic_layers, sample


def selection(work):
    stage1 = work/"stage1_pilot"
    gatepath = stage1/"stage1_gate_comparison.json"
    gate = json.loads(gatepath.read_bytes())
    eq = json.loads((stage1/"s0_equivalence.json").read_bytes())
    require(eq["passed"] is True and eq["rows"] == 60 and eq["manifest_sha256"] ==
            sha((stage1/"S0_baseline/manifest.csv").read_bytes()), "S0 equivalence")
    require(gate["rows"]==360 and set(gate["schemes"])==set(SCHEMES)-{"S0_baseline"}, "Incomplete Stage 1")
    for scheme in SCHEMES:
        scores = stage1/scheme/"scores.csv"
        require(sha(scores.read_bytes())==gate["input_sha256"][f"{scores.name}:{scheme}"], f"Stale {scores}")
    lineage = {"stage1_gate_sha256":sha(gatepath.read_bytes())}
    if gate["next_stage"] == 3:
        scheme = gate["selected"]
        require(gate["schemes"][scheme]["passed"] is True,"Stage 1 winner did not pass")
        return None, scheme, lineage
    require(gate["next_stage"]==2 and not any(d["passed"] for d in gate["schemes"].values()),"Stage branch")
    path = work/"stage2/stage2_gate_comparison.json"
    second = json.loads(path.read_bytes())
    require(second["next_stage"]==3 and second["passed"] is True, "No Stage 2 winner")
    require(second["selected_arm"] in ("T1_beta25_80s","T2_beta25_relaxed") and
            second["selected_scheme"] in SCHEMES, "Unknown training arm or schedule")
    require(second["selected_scheme"] in ("S0_baseline",gate["stage2_schedule"]),"Unexpected Stage 2 schedule")
    arm = second["selected_arm"]
    require(sha((work/"stage2"/arm/"prepared.json").read_bytes()) == second["prepared_sha256"][arm],
            "Stale selected training arm")
    lineage["stage2_gate_sha256"] = sha(path.read_bytes())
    return second["selected_arm"],second["selected_scheme"],lineage


def fit_all(work, cloud, arm):
    import train
    train.SOURCES,train.STYLES = archive.SOURCES,archive.STYLES
    train.RATES = {"R005":(.005,3.5), "R0075":(.0075,2.2), "R010":(.010,1.5), "R015":(.015,1.),
                   "R020":(.020,1.), "R035":(.035,.60), "R055":(.055,.30), "R080":(.080,.12),
                   "R120":(.120,.044), "R160":(.160,.018), "R220":(.220,.006)}
    dest = work/"stage3_kodak24"/arm
    dest.mkdir(parents=True,exist_ok=True)
    train.run(SimpleNamespace(arm=arm,cloud=cloud,inputs=work/"inputs"),dest)


def full_roster(work,cloud,arm):
    roster = {}
    for root,r in archive.archive_rows(work/"inputs",cloud):
        key = (r["source"],r["tag"],r["style"])
        require(key not in roster, f"Duplicate archive row {key}")
        roster[key] = root,r
    expected = set(product(archive.SOURCES,archive.TAGS,archive.STYLES))
    require(set(roster)==expected,"Incomplete historical grid")
    if arm:
        dest = work/"stage3_kodak24"/arm
        rows = json.loads((dest/"prepared.json").read_bytes())
        fitted = {(r["source"],r["tag"],r["style"]):(dest,r) for r in rows}
        require(len(rows)==len(fitted) and set(fitted)=={k for k in expected if k[1]!="R_text"},
                "Incomplete full-panel trained grid")
        roster.update(fitted)
    return roster


def run(work,cloud,arm,scheme,lineage,verify):
    root = work/"stage3_kodak24"
    inputs,a2 = work/"inputs",cloud/"A2-kodak24"
    sys.path[:0] = [str(inputs),str(a2)]
    import codec_a3r4 as codec
    import wire

    codec.initialize()
    rx = a2/"received"
    manifest = json.loads((rx/"manifest.json").read_bytes())
    sources = {r["id"]:r for r in manifest["sources"]}
    styles = {r["id"]:r for r in manifest["styles"]}
    roster = full_roster(work,cloud,arm)
    packets, audits = {}, {}
    for key,(directory,row) in roster.items():
        s,t,st = key
        expected = directory/row.get("reference_npy",f"fit/{s}-{t}/reference.npy")
        require(expected.is_file(),f"Missing independent coefficients: {expected}")
        adapter,_,info = verified_stream(codec,wire,styles,rx,directory,row)
        meta = adapter[0]
        require((meta["caption"],meta["width"],meta["height"]) ==
                (sources[s]["caption"],sources[s]["width"],sources[s]["height"]), f"Source identity: {key}")
        if (s,t) in packets:
            require(packets[s,t][1].tobytes()==adapter[1].tobytes(), f"Conflicting source vector {key}")
        packets[s,t] = adapter
        audits[key] = info
    atomic(root/"wire_audit.csv",csv_bytes([dict(source=s,tag=t,style=st,**a) for (s,t,st),a in audits.items()]))
    if verify:
        return
    os.environ.setdefault("VAA_CODE_ROOT",str(cloud/"kodak-style-routes-20261127/full24_baseline"))
    import receiver
    from style_condition.kodak24_receive import read_styles
    runtime = SimpleNamespace(model=cloud/"vaa-r5/models/Qwen-Image", upstream=cloud/"vaa-r5/src/upstream",
                              vaa=cloud/"omni22-cfg-trial-20261120/runtime")
    runtime_id = receiver.native.gpu_identity(runtime)
    torch = receiver.native.codec.torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    backend = receiver.native.AnchorQwen(runtime)
    desc = read_styles(rx/"style_prompts.json")
    prompts = {(s,st): f"{desc[st]} {sources[s]['caption']}" for s,st in product(archive.SOURCES,archive.STYLES)}
    schedule = SCHEMES[scheme]
    pins = json.loads((cloud/"A3-kodak24-new10-20261203/input-sha256.json").read_bytes())
    code = {p.name:sha(p.read_bytes()) for p in (Path(__file__),HERE.parent/"receiver/sampler.py",
                                                  HERE.parent/"receiver/packets.py")}
    rows = []
    with torch.inference_mode():
        embed = backend.embed(sorted({"",*prompts.values(),*(sources[s]["caption"] for s in archive.SOURCES)}))
        sf = receiver.extract_factors(backend,{st:receiver.read_adapter(rx/styles[st]["bank"],styles[st]["bank_sha256"])
                                               for st in archive.STYLES})
        backend.vae.to("cuda")
        if getattr(backend.model,"is_cache_enabled",False):
            backend.model.disable_cache()
        for s in archive.SOURCES:
            cf = receiver.extract_factors(backend,{t:packets[s,t] for t in archive.TAGS})
            ref = cloud/f"A3-kodak24-lowrate-20261205/results/reference/{s}.png"
            require(sha(ref.read_bytes())==pins[s]["png"],f"Reference mismatch: {ref}")
            for t,st in product(archive.TAGS,archive.STYLES):
                audit = audits[s,t,st]
                meta = packets[s,t][0]
                cfg = dict(width=meta["width"],height=meta["height"],seed=42,denoise_steps=30,sigma=1,cfg=4,native_cfg=True)
                image = root/"out"/f"{s}-{t}"/f"{st}.png"
                receipt = image.with_suffix(".json")
                rec = dict(source=s,tag=t,style=st,scheme=scheme,training_arm=arm,**lineage,**cfg,**audit,
                           runtime=runtime_id,schedule=asdict(schedule),caption=sources[s]["caption"],
                           positive_prompt=prompts[s,st],negative_prompt="",code_sha256=code)
                old = json.loads(receipt.read_bytes()) if receipt.exists() else {}
                same = all(old.get(k)==v for k,v in json.loads(json.dumps(rec)).items())
                if not (same and image.exists() and old.get("output_sha256")==sha(image.read_bytes())):
                    with dynamic_layers(backend.model,cf[t],sf[st]) as state:
                        z,trace = sample(backend,cfg["width"],cfg["height"],schedule,state,
                                         embed[rec["caption"]],embed[rec["positive_prompt"]],embed[""])
                    buf = BytesIO()
                    backend.render(z,cfg).save(buf,format="PNG")
                    atomic(image,buf.getvalue())
                    atomic(receipt,json.dumps(dict(**rec,**trace,output_sha256=sha(buf.getvalue())),indent=2).encode())
                rows.append(dict(id=f"A7-{s}-{t}-{st}",source=s,tag=t,style=st,scheme=scheme,
                                 training_arm=arm or "archived",reference=str(ref),image=str(image),receipt=str(receipt),
                                 installed_bpp=audit["installed_bpp"],first_use_bpp=audit["first_use_bpp"]))
            atomic(root/"progress.csv",csv_bytes(rows))
            print(f"{len(rows)}/{len(roster)} complete",flush=True)
    atomic(root/"manifest.csv",csv_bytes(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path("/root/a7"))
    p.add_argument("--cloud",type=Path,default=Path("/root/cloud-storage"))
    p.add_argument("--mode",choices=("refit","verify-only","render"),required=True)
    a = p.parse_args()
    work,cloud = a.work.resolve(),a.cloud.resolve()
    require(not work.is_relative_to(cloud),"Working directory in read-only archive")
    arm,scheme,lineage = selection(work)
    out = work/"stage3_kodak24"
    out.mkdir(parents=True,exist_ok=True)
    with (out/".stage3.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.mode=="refit":
            require(arm is not None,"Selected receiver uses archived packets")
            fit_all(work,cloud,arm)
        else:
            run(work,cloud,arm,scheme,lineage,a.mode=="verify-only")


if __name__=="__main__":
    main()
