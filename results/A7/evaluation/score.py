"""Score one rendered pilot scheme with the archived A6 free-mode evaluator."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pilot import STYLES, FROZEN, FR, LIMITS, atomic, number, panel, read, sha

PYTHON = "/tmp/a5-nr-env/bin/python"
PINS = {"transformers":"4.37.2","numpy":"2.2.6","Pillow":"12.1.1","pyiqa":"0.1.13","timm":"1.0.31"}
WEIGHTS = {"koniq_sha256":"9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c",
           "nr_r03_sha256":"ed434f0fe1d28ed260f9eedb78c5a23e0184b2996571430fedb179a98d9e431b",
           "freeze_sha256":"727c4a9a918f1b50a94b607f90c21d0d43302b8ef02d8289d7bacab77ce3e5a7"}
CLIP_CSD = {
    "results/codec-demo/centers.npz":"fd6dac4136f4348b75b0d95b7e230519a5820b172ff369a266c5418576dc8082",
    "work/models/preferences/csd-vit-l/pytorch_model.bin":"40e92fad63a361b8136100cd234c42d401ef9b34ff1748234318929ebcc7e7a1",
    "work/models/preferences/clip-vit-base-patch32/pytorch_model.bin":"a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
}


def assets(manifest, image_root, reference_root):
    rows = read(manifest)
    panel(rows)
    if len({r["id"] for r in rows}) != len(rows) or len({r["scheme"] for r in rows}) != 1:
        raise ValueError("expected one scheme and unique row ids")
    for row in rows:
        for field, base in (("image", image_root), ("reference", reference_root)):
            path = (base / row[field]).resolve(strict=True)
            path.relative_to(base.resolve())
            row[field] = str(path)
            row[field + "_sha256"] = sha(path)
        if row.get("receipt"):
            path = (image_root / row["receipt"]).resolve(strict=True)
            path.relative_to(image_root.resolve())
            receipt = json.loads(path.read_text())
            if receipt["output_sha256"] != row["image_sha256"]:
                raise ValueError(f"render receipt does not match {row['id']}")
    return rows


def run_frozen(evaluator, rows, directory, device):
    versions = {p:version(p) for p in PINS}
    if sys.executable != PYTHON or versions != PINS:
        raise RuntimeError(f"frozen environment mismatch: {sys.executable}, {versions}")
    inputs, out = directory / "inputs.csv", directory / "points.csv"
    atomic(inputs, rows)
    clip_cli = Path(os.environ.get("A6_CLIPCSD_CLI", "/root/a6/clipcsd/clip_csd_a6.py"))
    clip_root = Path(os.environ.get("CLIPCSD_ROOT", clip_cli.parent / "root"))
    clip_weights = {name: sha(clip_root / name) for name in CLIP_CSD}
    if clip_weights != CLIP_CSD:
        raise ValueError("CSD/CLIP weight or centre hash mismatch")
    processes = []

    class RecordedProcess(subprocess.Popen):
        def __init__(self, args, **kwargs):
            super().__init__(args, **kwargs)
            processes.append({"script":str(args[2]), "pid":self.pid, "python":str(args[0])})

    args = [str(evaluator), "--mode", "free", "--input", str(inputs), "--asset-root", "/",
            "--output", str(out), "--device", device]
    env = {"A6_EVAL_PYTHON":PYTHON, "A6_WORK":str(directory / "work"),
           "PYTHONDONTWRITEBYTECODE":"1"}
    with patch.dict(os.environ, env), patch.object(sys,"argv",args), patch.object(subprocess,"Popen",RecordedProcess):
        runpy.run_path(str(evaluator),run_name="__main__")

    if len({p["pid"] for p in processes}) != 3 or any(p["python"] != PYTHON for p in processes):
        raise RuntimeError(f"invalid frozen backend processes: {processes}")
    official = json.loads((directory / "official_nr_receipt.json").read_text())
    if official["points_sha256"] != sha(out) or official["rows"] != len(rows):
        raise ValueError("A6 official receipt does not match scores")
    if not all(official["evalbundle"][k] == v for k,v in WEIGHTS.items()):
        raise ValueError("Style-TOPIQ or KonIQ weights do not match A6")
    lpips = json.loads((directory / "work/evaluation/free_lpips.csv").read_text())["receipt"]
    return read(out), dict(python=sys.executable, python_version=platform.python_version(),
                           versions=versions, backends=processes, evaluator_sha256=sha(evaluator),
                           official=official, lpips_worker=lpips, clip_csd_weights=clip_weights)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "image-root", "reference-root", "output"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--evaluator",type=Path,default=Path("/root/repo/results/A6/ultralow-under-015/evaluate_ultralow.py"))
    p.add_argument("--device",default="cuda")
    a = p.parse_args()
    rows = assets(a.manifest, a.image_root, a.reference_root)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".a7-score-",dir=a.output.parent) as tmp:
        run_dir = Path(tmp)
        scores,receipt = run_frozen(a.evaluator,rows,run_dir,a.device)
        # Preserve the exact bytes bound by the A6 receipt after its scratch directory closes.
        archive = a.output.parent / (a.output.stem + "_frozen")
        archive.mkdir(exist_ok=True)
        backend_dir = run_dir / "work" / "evaluation"
        archived = [run_dir / "points.csv", run_dir / "official_nr_receipt.json",
                    backend_dir / "free_inputs.csv", backend_dir / "free_a5.csv",
                    backend_dir / "free_a5.receipt.json", backend_dir / "free_lpips.csv",
                    backend_dir / "free_clipcsd.csv"]
        receipt["frozen_files_sha256"] = {file.name: sha(file) for file in archived}
        for file in archived:
            file.replace(archive / file.name)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "stage0"))
    from baseline import FullReference
    scorer = FullReference(device=a.device, torch_hub=os.environ.get("A6_LPIPS_HUB"), include_rgb_ms=True)
    table = panel(scores)
    inputs = {r["id"]:r for r in rows}
    for (src,style,tag),row in table.items():
        metadata = inputs[row["id"]]
        row.update(metadata)
        row.update(scorer.score(Path(row["image"]),Path(row["reference"])))
        other = [number(table[src,s,tag],"nr_r03_prediction_"+style) for s in STYLES if s != style]
        own = number(row,"nr_r03_target_style_score")
        row["nr_r03_selectivity_pilot4"] = sum((own > x) + 0.5*(own == x) for x in other)/len(other)
        for key in (*FROZEN,*FR,*LIMITS):
            number(row,key)
    atomic(a.output,scores)
    receipt.update(manifest_sha256=sha(a.manifest), scores_sha256=sha(a.output),
                   nr_r03_selectivity="A6 ten-style estimand unavailable for four-style pilot")
    atomic(a.output.with_suffix(".receipt.json"),receipt)


if __name__ == "__main__":
    main()
