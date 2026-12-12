"""Wait for complete V2 manifests and score each arm with the frozen A7 evaluator."""
import argparse
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from route_a_render import DEV_RATES, DEV_SOURCES, SCHEDULES


HYBRID = ("A3R5_sigma085", "A3R5_sigma090")
STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
PYTHON = "/tmp/a5-nr-env/bin/python"
TOOLS = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_manifest(source, output, reference, scheme, audit_path):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    hybrid = scheme in HYBRID
    rates = DEV_RATES[1:] if hybrid else DEV_RATES
    expected = set(product(DEV_SOURCES, rates, STYLES))
    key = lambda r: (r["source"], r["tag"], r["style"])
    if len(rows) != len(expected) or {key(row) for row in rows} != expected:
        raise ValueError(f"Incomplete or duplicated declared panel: {source}")
    audits = {key(row): row for row in json.loads(audit_path.read_text())} if hybrid else {}
    for row in rows:
        s, tag, st = key(row)
        if row["scheme"] != scheme:
            raise ValueError(f"Mismatched manifest scheme: {source}")
        img = source.parent / f"{s}-{tag}" / f"{st}.png"
        receipt = img.with_suffix(".json")
        record = json.loads(receipt.read_bytes())
        if any(record[k] != row[k] for k in ("source", "tag", "style", "scheme")):
            raise ValueError(f"Mismatched render receipt: {receipt}")
        if record["output_sha256"] != digest(img):
            raise ValueError(f"Render SHA-256 mismatch: {img}")
        if float(row["installed_bpp"]) != int(record["installed_bytes"]) * 8 / 393216:
            raise ValueError(f"Physical-byte mismatch: {receipt}")
        if hybrid:
            wire = audits[s, tag, st]
            if any(record[k] != wire[k] for k in ("stream_sha256", "installed_bytes", "webp_sha256", "theta_sha256")):
                raise ValueError(f"A3R5 differs from independent wire audit: {receipt}")
            config = record["config"]
            sigma = int(scheme[-3:]) / 100
            grid = record["used_sigmas"]
            exact_start = abs(grid[0] - sigma) <= 1e-7
            if (config["sigma"] != sigma or config["seed"] != 42 or config["cfg"] != 4 or
                    not exact_start or grid[-1] != 0 or not all(x > y for x, y in zip(grid, grid[1:]))):
                raise ValueError(f"A3R5 sigma trajectory differs: {receipt}")
            row.update({k: record[k] for k in ("stream_sha256", "installed_bytes", "webp_sha256", "theta_sha256")})
        row.update(image=str(img.resolve()), receipt=str(receipt.resolve()),
                   reference=str((reference / f"{s}.png").resolve()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_hybrid():
    sys.path.insert(0, str(TOOLS / "a7-code/evaluation"))
    import pilot
    import score

    pilot.RATES = DEV_RATES[1:]
    pilot.KEYS = tuple(product(DEV_SOURCES, STYLES, pilot.RATES))
    score.main()


def queue():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--a7", type=Path, default=Path("/root/a7"))
    p.add_argument("--reference", type=Path, default=Path("/root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference"))
    p.add_argument("--evaluator", type=Path, default=Path("/root/repo/results/A6/ultralow-under-015/evaluate_ultralow.py"))
    p.add_argument("--audit", type=Path, default=TOOLS / "a3r5-wire-audit.json")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--schemes", nargs="+", choices=(*HYBRID, *SCHEDULES), default=(*HYBRID, *SCHEDULES))
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    a.root = a.root.resolve()
    env = dict(os.environ)
    defaults = {
        "PYTHONDONTWRITEBYTECODE": "1", "USE_TF": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VAA_CODE_ROOT": "/root/cloud-storage/kodak-style-routes-20261127/full24_baseline",
        "CLIPCSD_ROOT": str(a.a7 / "clipcsd/root"),
        "A6_CLIPCSD_CLI": str(a.a7 / "inputs/reproduce/clipcsd/clip_csd_a6.py"),
        "A6_LPIPS_CLI": str(a.a7 / "inputs/reproduce/lpips/lpips_a6.py"),
        "A6_LPIPS_HUB": str(a.a7 / "models/hub"), "TORCH_HOME": str(a.a7 / "models"),
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
    }
    for k, v in defaults.items():
        env.setdefault(k, v)
    pending = list(dict.fromkeys(a.schemes))
    while pending:
        for scheme in pending[:]:
            hybrid = scheme in HYBRID
            folder = a.root / ("hybrid" if hybrid else "dev") / scheme
            source = folder / "manifest.csv"
            if not source.is_file():
                continue
            output = a.root / "scores" / scheme / "scores.csv"
            manifest = output.with_name("normalized-manifest.csv")
            normalized_manifest(source, manifest, a.reference, scheme, a.audit)
            receipt = output.with_suffix(".receipt.json")
            info = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
            if not (output.is_file() and info.get("manifest_sha256") == digest(manifest)
                    and info.get("scores_sha256") == digest(output)):
                entrypoint = ([str(Path(__file__).resolve()), "_hybrid"] if hybrid else
                              [str(TOOLS / "route_a_score.py"), str(TOOLS / "a7-code"), "dev"])
                subprocess.run([PYTHON, "-B", *entrypoint, "--manifest", str(manifest),
                                "--image-root", str(folder), "--reference-root", str(a.reference),
                                "--device", a.device, "--evaluator", str(a.evaluator), "--output", str(output)],
                               env=env, check=True)
            print(f"Scored {scheme}: {output}", flush=True)
            pending.remove(scheme)
        if pending and not a.once:
            time.sleep(20)
        else:
            break
    if pending:
        print("Awaiting complete manifests: " + ", ".join(pending), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_hybrid":
        sys.argv.pop(1)
        score_hybrid()
    else:
        queue()
