"""Score received A3R3 images using hash-bound official workers and frozen preference models."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREV = HERE.parent / "new10-pipeline"
OFFICIAL = HERE.parent / "rd-k32768/score.py"
CACHE = HERE / "evaluation"
STYLES = tuple(json.loads((PREV/"roster.json").read_bytes())["styles"])
WORKERS = ("fr", "ms_ssim", "lpips", "dists", "dinov2", "clip_i", "csd",
           "liqe", "qualiclip", "qrealign", "topiq_nr")
ASSETS = HERE.relative_to(ROOT) / "assets"
spec = importlib.util.spec_from_file_location("official", OFFICIAL)
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(warmup=False):
    if warmup:
        batches = [(PREV.relative_to(ROOT), json.loads((PREV/"header-ablation/r020/rows.json").read_bytes()))]
    else:
        batches = [(ASSETS, json.loads(p.read_bytes())) for p in sorted((ROOT/ASSETS).glob("stage-*/verified/*.json"))]
    refs = json.loads((HERE/"input-sha256.json").read_bytes())
    rows, keys = [], set()
    for folder, batch in batches:
        for r in batch:
            r = dict(r)
            source, tag, style = r["source"], r["tag"], r["style"]
            key = (source, tag, style)
            assert key not in keys and style in STYLES and source in refs
            keys.add(key)
            assert r["container"] == "A3R3" and r["max_abs_error"] == 0
            for col in ("image", "stream", "receipt"):
                r[col] = (folder/r[col]).as_posix()
            r.update(reference=f"experiments/kodak_style_routes/full24/input/sources/{source}.png",
                     reference_sha256=refs[source]["png"])
            rows.append(r)
    if not rows:
        raise ValueError("No verified A3R3 images in the selected inventory")
    return sorted(rows, key=lambda r:(r["source"],r["tag"],STYLES.index(r["style"])))


def snapshot(rows):
    data = json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False).encode()
    token = hashlib.sha256(data).hexdigest()
    path = CACHE/"inventories"/(token+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.is_file():
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(data)
        temp.replace(path)
    return path


def command(args, cpu=False):
    env = dict(os.environ)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "1" if cpu else "2"
    pkg = Path.home()/"AppData/Local/Temp/a3-score-packages"
    paths = [str(p) for p in (pkg,ROOT/"work/kodak-nr/liqe/vendor",ROOT/"work/topiq/vendor") if p.exists()]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    runner = [sys.executable]
    if cpu and os.name == "nt":
        runner.extend(["-X", "faulthandler", "-c",
                       "import os,runpy,sys,torch; torch.backends.mkldnn.enabled=False; "
                       "sys.argv=sys.argv[1:]; sys.path.insert(0,os.path.dirname(sys.argv[0])); "
                       "runpy.run_path(sys.argv[0],run_name='__main__')"])
    subprocess.run([*runner,*map(str,args)],env=env,check=True)


def run_official(path, workers, cpu):
    for name in workers:
        dst = CACHE/"scores"/(name+".json")
        if not dst.exists():
            merged = {}
            for base in (PREV.parent/"rd-k32768", PREV, PREV/"header-ablation"):
                old = base/"scores"/dst.name
                if old.is_file():
                    merged.update(json.loads(old.read_bytes()))
            official.write_json(dst,merged)
        # Cache identities include metric, scorer implementation, weights, image and applicable reference.
        args = [OFFICIAL,"--worker",name,"--input",path,"--workspace",CACHE]
        # Some Windows CPU backends exit part-way through a batch. Only retry a
        # native access violation if the preceding process durably added scores.
        for attempt in range(3):
            before = dst.stat().st_size
            try:
                command(args,cpu)
                break
            except subprocess.CalledProcessError as exc:
                if exc.returncode & 0xffffffff != 0xc0000005 or dst.stat().st_size <= before or attempt == 2:
                    raise


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def run_v1(path,cpu):
    command([PREV/"style_topiq_diagnostics.py","predict","--input",path,"--output",CACHE/"style-v1.csv"],cpu)


def run_v2(path,cpu):
    joint = HERE.parent/"joint-topiq-fr"
    frozen = json.loads((joint/"joint_fr_frozen.json").read_bytes())
    entry = "joint_nr_skip.py" if "skip_weight" in frozen else "train_joint.py"
    command([joint/entry,"--input",path,"--predictions",CACHE/"style-v2.csv"],cpu)


def watch(args):
    progress = CACHE/"scoring-progress.json"
    last = json.loads(progress.read_bytes())["rows"] if progress.exists() else 0
    while True:
        count = 10*sum(1 for _ in (ROOT/ASSETS).glob("stage-*/verified/*.json"))
        if count != 960 and count-last < args.batch_images:
            time.sleep(45)
            continue
        rows = inventory()
        path = snapshot(rows)
        print(f"Scoring {len(rows)} images on snapshot {path.stem}",flush=True)
        run_official(path,WORKERS,args.cpu)
        run_v1(path,args.cpu)
        if args.include_v2:
            run_v2(path,args.cpu)
        last = len(rows)
        if last == 960:
            join(rows,path,args.include_v2)
        official.write_json(progress,dict(rows=last,inventory_sha256=sha(path),v2_included=args.include_v2))
        if last == 960:
            return


def join(rows, path, has_v2):
    workers = {}
    receipts = {}
    for metric in WORKERS:
        receipt = json.loads((CACHE/"scores"/(metric+".receipt.json")).read_bytes())
        assert receipt["inventory_sha256"] == sha(path) and receipt["scored"] == len(rows) and receipt["missing"] == 0
        assert receipt["protocol"] == official.stamp([sha(OFFICIAL),metric,sorted(receipt["weights_sha256"].values())])
        if metric not in ("fr", "ms_ssim"):
            assert receipt["weights_sha256"]
        workers[metric] = json.loads((CACHE/"scores"/(metric+".current.json")).read_bytes())
        assert len(workers[metric]) == len(rows)
        cache = json.loads((CACHE/"scores"/(metric+".json")).read_bytes())
        for r, values in zip(rows,workers[metric],strict=True):
            assert cache[official.cache_key(r,metric,receipt["protocol"])] == values
        receipts[metric] = receipt
    nr_metrics = ("liqe", "qrealign", "topiq_nr")
    for metric in nr_metrics:
        historical = json.loads((PREV/"scores"/(metric+".receipt.json")).read_bytes())
        assert historical["protocol"] == receipts[metric]["protocol"]
        assert sorted(historical["weights_sha256"].values()) == sorted(receipts[metric]["weights_sha256"].values())
    pids = [receipts[m]["pid"] for m in nr_metrics]
    assert len(set(pids)) == 3
    pref = csv_rows(CACHE/"style-v1.csv")
    if has_v2:
        v2 = csv_rows(CACHE/"style-v2.csv")
    assert len(rows) == len(pref) and (not has_v2 or len(rows)==len(v2))
    assert json.loads((CACHE/"style-v1.receipt.json").read_bytes())["scores_sha256"] == sha(CACHE/"style-v1.csv")
    for i,r in enumerate(rows):
        for m,current in workers.items():
            assert official.valid(current[i],m)
            r.update(current[i])
        q = pref[i]
        assert (q["source"],q["tag"],q["style"],q["style_topiq_image_sha256"],q["style_topiq_reference_sha256"]) == (
            r["source"],r["tag"],r["style"],r["image_sha256"],r["reference_sha256"])
        r.update(style_topiq_nr=q["style_topiq_nr"], style_topiq_fr_v1=q["style_topiq_fr"],
                 style_topiq_fr_v2="", top1_hit=int(r["target_rank"]==1))
        for s in STYLES:
            r["style_topiq_nr__"+s] = q["style_topiq_nr_"+s]
        if has_v2:
            v = v2[i]
            assert (v["image"],v["reference"],v["style"]) == (r["image"],r["reference"],r["style"])
            for field in ("style_topiq_fr_v2",*("style_topiq_fr_v2__"+s for s in STYLES)):
                val = float(v[field])
                assert math.isfinite(val)
                r[field] = val
    write_csv(HERE/"a3_kodak24_points.csv",rows)
    official.write_json(CACHE/"metric-provenance.json",dict(count=len(rows),distinct_official_nr_pids=pids,
        frozen=True, official_nr_distinct_pids=True, frozen_nr_against="new10-pipeline/scores",
        official_script_sha256=sha(OFFICIAL),inventory_sha256=sha(path),frozen_receipts=receipts,v2_included=has_v2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inventory","official","v1","v2","join","watch"))
    p.add_argument("--workers", nargs="+", choices=WORKERS, default=WORKERS)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--warmup", action="store_true",help="Pre-score the 30 authorized R020 images before transfer")
    p.add_argument("--include-v2", action="store_true",help="Join the frozen v2 outputs")
    p.add_argument("--batch-images", type=int, default=120, help="Minimum new received images per scoring pass")
    args = p.parse_args()
    if args.action == "watch":
        if args.batch_images <= 0:
            p.error("--batch-images must be positive")
        watch(args)
        return
    rows = inventory(args.warmup)
    path = snapshot(rows)
    print(f"{len(rows)} verified image records, inventory {path.name}",flush=True)
    if args.action == "official":
        run_official(path,args.workers,args.cpu)
    elif args.action == "v1":
        run_v1(path,args.cpu)
    elif args.action == "v2":
        run_v2(path,args.cpu)
    elif args.action == "join":
        assert len(rows)==960 and not args.warmup
        join(rows,path,args.include_v2)


if __name__ == "__main__":
    main()
