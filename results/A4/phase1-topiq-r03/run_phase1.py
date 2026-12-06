"""Schedule the 256px A4 screen, seed replications and two-stage online bridge runs."""
import argparse
from dataclasses import dataclass, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


SEEDS = (20261120, 20261121, 20261122)
MODES = ("fr", "nr")
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Candidate:
    mode: str
    weight: float
    queue: int = 0
    rank: str = "plcc"
    crop: bool = False
    variant: str = "post-attention"
    ref_weight: float = 0.
    seed: int = SEEDS[0]

    def name(self):
        return (f"{self.mode}-{self.variant}-l{round(self.weight*100):02d}-q{self.queue}"
                f"-{self.rank}{'-crop' if self.crop else ''}"
                f"{'-ref05' if self.ref_weight else ''}-s{self.seed}")


def save(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_verified(run):
    report = json.loads((run / "dev_report.json").read_bytes())
    for field, name in (("checkpoint_sha256", "best.pt"), ("dev_predictions_sha256", "dev_predictions.csv")):
        if sha(run / name) != report[field]:
            raise ValueError(f"Candidate file differs from its own report: {run}/{name}")
    if not report["gradient_smoke"]["passed"]:
        raise ValueError(f"First-step gate failed for {run}")
    return report


class Schedule:
    def __init__(self, args):
        self.args = args
        self.runs = args.output
        self.reports = {}
        self.record = {"selection": {}, "runs": {}, "gate": {}}

    def run(self, trial, parent=None):
        args = self.args
        name = trial.name()
        run = self.runs / name
        if trial in self.reports:
            return self.reports[trial]
        epochs = {"post-attention": 24, "mid-bridge": 16, "mid-bridge-layer4": 10}[trial.variant]
        cmd = [sys.executable, "-u", str(HERE / "train_style_r03.py"),
               "--repo", str(args.repo), "--asset-root", str(args.assets),
               "--manifest", str(args.manifest), "--output", str(run),
               "--mode", trial.mode, "--variant", trial.variant, "--seed", str(trial.seed),
               "--epochs", str(epochs), "--patience", "6", "--head-lr", "0.0001",
               "--batch-size", str(args.batch_size), "--eval-batch-size", str(args.eval_batch),
               "--plcc-weight", str(trial.weight), "--plcc-queue-size", str(trial.queue),
               "--rank-loss", trial.rank, "--reference-rank-weight", str(trial.ref_weight),
               "--precision", args.precision, "--workers", str(args.workers), "--no-dev-tiers", "--resume"]
        if args.rgb_cache:
            cmd.extend(["--rgb-cache", str(args.rgb_cache)])
        if trial.crop:
            cmd.append("--crop")
        if trial.mode == "fr" and trial.variant != "post-attention":
            cmd.extend(["--gate-init", "kadid"])
        if parent:
            cmd.extend(["--init-checkpoint", str(self.runs / parent.name() / "best.pt")])
        run.mkdir(exist_ok=True)
        save(self.runs / "status.json", {"state": "running", "candidate": name, "unix": time.time()})
        print(f"Starting {name}", flush=True)
        with (run / "launch.log").open("ab", buffering=0) as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            save(self.runs / "status.json", {"state": "failed", "candidate": name, "code": proc.returncode})
            raise RuntimeError(f"Candidate exited {proc.returncode}: {run}/launch.log")
        report = read_verified(run)
        self.reports[trial] = report
        self.record["runs"][name] = {
            "dev": report["dev"]["macro"], "score": report["selection"]["score"],
            "epoch": report["selection"]["epoch"], "weights": report["selection"]["weights"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "correct_ref_win": (report.get("ref_mismatch") or {}).get("matched_preference_win_rate")}
        save(self.runs / "sweep.json", self.record)
        print(f"Finished {name} {self.record['runs'][name]}", flush=True)
        return report

    def best(self, trials):
        # Stable order favors the simpler preceding control on an exact tie.
        return max(trials, key=lambda t: self.reports[t]["selection"]["score"])

    def run_sweep(self):
        arms = {m: [] for m in MODES}
        for weight in (.25, .15, .50):
            for mode in MODES:
                trial = Candidate(mode, weight)
                self.run(trial)
                arms[mode].append(trial)
        top_lambda = {m: self.best(arms[m]) for m in MODES}
        if self.args.stage == "screen":
            self.record["selection"]["lambda"] = {m:t.name() for m,t in top_lambda.items()}
            return
        for options in ({"queue": 64}, {"rank": "pairwise"}, {"crop": True}):
            for mode in MODES:
                trial = replace(top_lambda[mode], **options)
                self.run(trial)
                arms[mode].append(trial)
        top = {m: self.best(arms[m]) for m in MODES}
        self.record["selection"]["post_attention"] = {m:t.name() for m,t in top.items()}
        for seed in SEEDS[1:]:
            for mode in MODES:
                self.run(replace(top[mode], seed=seed))
        for mode in MODES:
            mean = {k:statistics.mean(self.reports[replace(top[mode],seed=s)]["dev"]["macro"][k]
                                      for s in SEEDS) for k in ("srcc", "plcc", "rmse")}
            passed = (mean["srcc"] > .8780 and mean["rmse"] < .1100 if mode == "nr"
                      else mean["srcc"] > .8731 and mean["plcc"] > .8882 and mean["rmse"] < .1103)
            self.record["gate"][mode] = {"three_seed_mean": mean, "phase1_1": passed}
        save(self.runs / "sweep.json", self.record)
        if self.args.stage == "confirm":
            return
        for mode in MODES:
            parent = top[mode]
            stage_a = replace(parent, variant="mid-bridge")
            options = [stage_a] if mode == "nr" else [stage_a, replace(stage_a, ref_weight=.05)]
            for trial in options:
                self.run(trial, parent)
            eligible = []
            baseline = self.reports[parent]["dev"]["macro"]
            for trial in options:
                result = self.reports[trial]
                macro = result["dev"]["macro"]
                if mode == "fr":
                    better = macro["srcc"] >= .878 and result["ref_mismatch"]["matched_preference_win_rate"] > .49580419
                else:
                    better = macro["srcc"] > baseline["srcc"] and macro["rmse"] < baseline["rmse"]
                if better:
                    eligible.append(trial)
            if eligible:
                selected = self.best(eligible)
                self.record["selection"][mode+"_bridge_seed20"] = selected.name()
                self.run(replace(selected, variant="mid-bridge-layer4"), selected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "assets", "manifest", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--rgb-cache", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch-size", type=int, choices=(32,16), default=32)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--precision", choices=("bf16","fp32"), default="bf16")
    p.add_argument("--stage", choices=("screen","confirm","bridge"), default="bridge")
    args = p.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with (args.output/".scheduler.lock").open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        sched = Schedule(args)
        sched.run_sweep()
        save(args.output/"sweep.json", sched.record)
        save(args.output/"status.json", {"state":"complete", "stage":args.stage, "unix":time.time()})


if __name__ == "__main__":
    main()
