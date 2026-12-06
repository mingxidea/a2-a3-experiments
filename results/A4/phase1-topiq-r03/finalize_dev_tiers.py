"""Replay the original R03 protocol to complete the archived three-tier FR evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "assets", "manifest", "rgb-cache", "degraded-cache", "runs"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("candidate", nargs="+")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    directory = args.runs.resolve()
    checkpoints = {}
    for report in directory.glob("*/dev_report.json"):
        rec = json.loads(report.read_bytes())
        checkpoints[rec["checkpoint_sha256"]] = report.parent / "best.pt"
    for name in args.candidate:
        run = directory / name
        if run.resolve().parent != directory:
            raise ValueError(f"Expected candidate name in the specified run directory: {name}")
        report = json.loads((run / "dev_report.json").read_bytes())
        spec = report["protocol"]
        if spec["mode"] != "fr":
            raise ValueError(f"Three reference tiers require an FR candidate: {name}")
        cmd = [sys.executable, "-u", str(Path(__file__).with_name("train_style_r03.py")),
               "--repo", str(args.repo), "--asset-root", str(args.assets), "--manifest", str(args.manifest),
               "--output", str(run), "--rgb-cache", str(args.rgb_cache),
               "--degraded-cache", str(args.degraded_cache), "--workers", str(args.workers), "--resume"]
        for key in ("mode", "variant", "gate_init", "seed", "epochs", "patience", "batch_size", "eval_batch_size",
                    "head_lr", "precision", "plcc_weight", "plcc_queue_size", "rank_loss", "reference_rank_weight"):
            cmd.extend(["--"+key.replace("_","-"), str(spec[key])])
        for flag in ("crop", "no_flip"):
            if spec[flag]:
                cmd.append("--"+flag.replace("_","-"))
        if spec["init_checkpoint_sha256"]:
            cmd.extend(["--init-checkpoint", str(checkpoints[spec["init_checkpoint_sha256"]])])
        subprocess.run(cmd, check=True)
        complete = json.loads((run / "dev_report.json").read_bytes())
        if complete["dev_reference_tiers"]["status"] != "complete":
            raise RuntimeError(f"Three-tier evidence incomplete for {name}")


if __name__ == "__main__":
    main()
