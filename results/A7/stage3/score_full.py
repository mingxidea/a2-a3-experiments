"""Score the completed full.py panel, using the exact frozen A6 workers, one rate at a time."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"evaluation"), str(HERE.parent/"stage0")]
from baseline import FullReference, KEY, PIXELS, TAGS, validate_grid
from pilot import atomic, number, read, sha
from score import run_frozen

FIELDS = ("dino_mix", "dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "lpips_cpu", "clip_i_cpu",
          "csd_cpu", "csd_top1", "official_topiq_nr_cpu", "liqe_cpu", "nr_r03_target_style_score",
          "nr_r03_selectivity", "psnr_db", "ssim", "ms_ssim", "ms_ssim_rgb", "dists")


def key(r):
    return tuple(r[k] for k in KEY)


def inputs(work):
    root = work/"stage3_kodak24"
    rows = read(root/"manifest.csv")
    validate_grid(rows, TAGS)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image id")
    # The renderer and evaluator each provide a different module named pilot.
    # Run its gate verification in its own interpreter, with no model construction.
    command = ("import full,json,sys; from pathlib import Path; from dataclasses import asdict; "
               "a,s,l=full.selection(Path(sys.argv[1])); print(json.dumps([a,s,l,asdict(full.SCHEMES[s])]))")
    arm,scheme,lineage,schedule = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", command, str(work)], cwd=HERE))
    archive = read(work/"stage0/baseline_12rate_fr_full.csv")
    wires = read(root/"wire_audit.csv")
    for table in (archive,wires):
        validate_grid(table,TAGS)
    base = {key(r):r for r in archive}
    wire = {key(r):r for r in wires}
    for r in rows:
        src,sty,tag = key(r)
        old, packet = base[key(r)],wire[key(r)]
        image = (root/"out"/f"{src}-{tag}"/(sty+".png")).resolve(strict=True)
        image.relative_to(root.resolve())
        receipt = image.with_suffix(".json").resolve(strict=True)
        receipt.relative_to(root.resolve())
        ref = Path(old["reference"]).resolve(strict=True)
        if any(Path(r[k]).resolve(strict=True)!=p for k,p in (("image",image),("receipt",receipt),("reference",ref))):
            raise ValueError(f"Unexpected paths: {r['id']}")
        rec = json.loads(receipt.read_bytes())
        expected = dict(source=src,style=sty,tag=tag,output_sha256=sha(image),scheme=scheme,
                        training_arm=arm,schedule=schedule,seed=42,denoise_steps=30,**lineage)
        for mode in ("installed","first_use"):
            byte_count = int(packet[mode+"_bytes"])
            measured = 8*byte_count/PIXELS
            if measured != number(r,mode+"_bpp") or measured != number(packet,mode+"_bpp"):
                raise ValueError(f"Rate mismatch: {r['id']}")
            expected[mode+"_bytes"] = byte_count
        for k in ("input_sha256","first_use_sha256","content_frame_sha256","theta_sha256","style_sha256"):
            expected[k] = packet[k]
        if (number(packet,"max_abs_error") or rec["max_abs_error"] or
            any(rec.get(k)!=v for k,v in expected.items()) or
            r["scheme"]!=scheme or r["training_arm"]!=(arm or "archived") or
            old["reference_sha256"]!=sha(ref)):
            raise ValueError(f"Receipt or byte-stream mismatch: {r['id']}")
        for name in ("native_sigmas","used_sigmas"):
            g = rec[name]
            if len(g)!=31 or g[-1]!=0 or not all(x>y for x,y in zip(g,g[1:])):
                raise ValueError(f"Time grid in {receipt}")
        r.update(image_sha256=expected["output_sha256"], reference_sha256=old["reference_sha256"],
                 receipt_sha256=sha(receipt), **{k:v for k,v in packet.items() if k not in r})
    return rows


def score(work, device):
    root = work/"stage3_kodak24"
    rows = inputs(work)
    evaluator = work/"inputs/evaluate_ultralow.py"
    defaults = {"CLIPCSD_ROOT":work/"clipcsd/root", "A6_CLIPCSD_CLI":work/"inputs/reproduce/clipcsd/clip_csd_a6.py",
                "A6_LPIPS_CLI":work/"inputs/reproduce/lpips/lpips_a6.py", "A6_LPIPS_HUB":work/"models/hub",
                "TORCH_HOME":work/"models"}
    for k,v in defaults.items():
        os.environ.setdefault(k,str(v))
    scorer = None
    combined, receipts = [], {}
    for tag in TAGS:
        subset = [r for r in rows if r["tag"]==tag]
        directory = root/"scores"/tag
        directory.mkdir(parents=True,exist_ok=True)
        current = directory/"manifest.csv"
        atomic(current,subset)
        cache,log = directory/"scored.csv",directory/"receipt.json"
        pins = {str(p.name):sha(p) for p in (current,evaluator,Path(__file__),HERE.parent/"evaluation/score.py",
                                             HERE.parent/"stage0/baseline.py")}
        previous = json.loads(log.read_bytes()) if log.exists() else {}
        artifacts=previous.get("frozen_files_sha256",{})
        if (previous.get("inputs")==pins and cache.exists() and previous["scored_sha256"]==sha(cache)
            and artifacts and all((directory/"frozen"/p).is_file() and sha(directory/"frozen"/p)==h
                                  for p,h in artifacts.items())):
            result = read(cache)
        else:
            with TemporaryDirectory(prefix=".frozen-",dir=directory) as tmp:
                temp=Path(tmp)
                result,meta=run_frozen(evaluator,subset,temp,device)
                raw={}
                for source in sorted(temp.rglob("*")):
                    if source.is_file():
                        relative=source.relative_to(temp)
                        destination=directory/"frozen"/relative
                        destination.parent.mkdir(parents=True,exist_ok=True)
                        raw[str(relative)]=sha(source)
                        source.replace(destination)
                meta["frozen_files_sha256"]=raw
            validate_grid(result,[tag])
            if scorer is None:
                scorer = FullReference(device,os.environ["A6_LPIPS_HUB"],include_rgb_ms=True)
            by_id = {r["id"]:r for r in subset}
            for r in result:
                m = by_id[r["id"]]
                if key(m)!=key(r):
                    raise ValueError(r["id"])
                r.update(m)
                r.update(scorer.score(m["image"],m["reference"]))
                for k in FIELDS:
                    number(r,k)
            atomic(cache,result)
            atomic(log,dict(inputs=pins,scored_sha256=sha(cache),weights_sha256=scorer.weights,**meta))
        combined.extend(result)
        receipts[tag]=sha(log)
        print(f"{tag}: {len(result)} verified rows",flush=True)
    validate_grid(combined,TAGS)
    final = root/"a7_kodak24_points.csv"
    atomic(final,combined)
    atomic(root/"scoring_receipt.json",dict(manifest_sha256=sha(root/"manifest.csv"),
                                           wire_audit_sha256=sha(root/"wire_audit.csv"),
                                           archive_sha256=sha(work/"stage0/baseline_12rate_fr_full.csv"),
                                           points_sha256=sha(final),per_tag_receipts_sha256=receipts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path("/root/a7"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=p.parse_args()
    work=a.work.resolve()
    if not (work/"stage3_kodak24/manifest.csv").is_file():
        p.exit(2,"Full render manifest is absent. Complete the locked Stage 3 render first.\n")
    with (work/"stage3_kodak24/.stage3.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        score(work,a.device)
