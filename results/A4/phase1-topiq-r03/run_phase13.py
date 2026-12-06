"""Paired-seed 256/384 × 10/22, followed by gated capacity and label ablations on Omni dev."""
import argparse
from dataclasses import dataclass, replace
import fcntl
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
SEEDS = (20261120, 20261121, 20261122)
WEAK = ("Ghibli", "Origami", "3D_Chibi")
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli")
DIGESTS = {
    "nr": ("946cd4eabae40b045efbe31dd363c35358fbd688d3c7744b5c4e7a850ce4da71",
           "82d70126cf6e6df123ddf577f735e49b149eacc0b68a371b2e4e9e580dc6ff4d",
           "eb5136cd23adfe7a7a82cb8c6c88cf3744dcbc74a9be7f9903320bfbe54f6271"),
    "fr": ("51278aeced3c37befe2b43ee2f023a91d0a5aa99f66261137dbceef472c27866",
           "735a6dbb4bf859e13f64d4399f447d0c8b590b19cc292ecc4d0e938ae7694410",
           "5ccf43871a18c296065f1ddab83d719c1253700dab8720948943a4d7e158799f"),
}
MANIFEST = "a055b77732363a302dd59942ffc46dc33814d4228dc80cf56487f1e60e9f4403"
EPOCHS = 16
STEPS = 47


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    tmp = path.with_name("." + path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def parent_run(root, mode, seed):
    name = "nr-mid-bridge-l50-q0-plcc" if mode == "nr" else "fr-mid-bridge-l15-q0-plcc-crop-ref05"
    return root / f"{name}-s{seed}"


@dataclass(frozen=True)
class Arm:
    size: int = 256
    aux: bool = False
    head: str = "narrow"
    weighting: str = "uniform"

    def name(self):
        return f"{self.size}-{'aux22' if self.aux else 'main10'}-{self.head}" + (
            "" if self.weighting == "uniform" else "-" + self.weighting)


FACTORS = (Arm(), Arm(aux=True), Arm(384), Arm(384, True))


def candidate_path(root, mode, arm, seed):
    return root / f"{mode}-{arm.name()}-s{seed}"


def protocol_settings(mode, seed):
    fr = mode == "fr"
    return dict(mode=mode, variant="mid-bridge", gate_init="kadid" if fr else "transfer",
                seed=seed, epochs=EPOCHS, patience=EPOCHS, batch_size=32, eval_batch_size=32, head_lr=.0001,
                precision="bf16", plcc_weight=.15 if fr else .50, plcc_queue_size=0, rank_loss="plcc",
                reference_rank_weight=.05 if fr else 0., crop=fr, no_flip=False)


def check_report(directory, mode, seed, arm=None):
    report = json.loads((directory / "dev_report.json").read_bytes())
    p = report["protocol"]
    initial = DIGESTS[mode][SEEDS.index(seed)]
    if (p != json.loads((directory / "protocol.json").read_bytes()) or p["input_sha256"] != MANIFEST
            or p["mode"] != mode or p["seed"] != seed or tuple(p["styles"]) != STYLES
            or p["variant"] != "mid-bridge" or p["reference_rank_weight"] != (.05 if mode == "fr" else 0.)
            or p["device_type"] != "cuda"):
        raise ValueError(f"Protocol/roster/seed/mode mismatch: {directory}")
    for name, field in (("best.pt", "checkpoint_sha256"), ("dev_predictions.csv", "dev_predictions_sha256")):
        if digest(directory / name) != report[field]:
            raise ValueError(f"Result SHA mismatch: {directory / name}")
    smoke = json.loads((directory / "gradient_smoke.json").read_bytes())
    if (smoke != report["gradient_smoke"] or not smoke["passed"] or smoke["violations"]
            or smoke["frozen_bn_modules"] != 53 or smoke["real_batch_size"] != 32):
        raise ValueError(f"Gradient audit failed: {directory}")
    if mode == "fr":
        tiers = report["dev_reference_tiers"]
        if (tiers["status"] != "complete" or tiers["n"] != 429 or tiers["split"] != "dev"
                or digest(directory / "dev_reference_tiers.csv") != tiers["csv_sha256"]):
            raise ValueError(f"Archived FR tiers incomplete: {directory}")
    if arm is None:
        if report["checkpoint_sha256"] != initial:
            raise ValueError(f"Phase 1.2 parent SHA mismatch: {directory}")
        return report
    opts = protocol_settings(mode, seed)
    if any(p[k] != v for k,v in opts.items()) or p["init_checkpoint_sha256"] != initial:
        raise ValueError(f"Paired common settings or source checkpoint differ: {directory}")
    ab = p["ablation"]
    ph = "narrow" if arm.head == "fresh-narrow" else arm.head
    if (p.get("head_initialization") == "fresh_narrow_from_paired_seed") != (ph != arm.head):
        raise ValueError(f"Head initialization mismatch: {directory}")
    expected = dict(size=arm.size, resize_mode="square", aux12=arm.aux, head=ph,
                    train_columns=22 if arm.aux else 10, dev_columns=10,
                    inverse_variance=arm.weighting=="invvar", label_noise_sigma=.015 if arm.weighting=="noise" else 0.)
    if any(ab[k] != v for k,v in expected.items()) or smoke["train_profile_count"] != expected["train_columns"]:
        raise ValueError(f"Ablation settings differ: {directory}")
    trace = json.loads((directory / "dev_trace.json").read_bytes())
    if ([row["epoch"] for row in trace] != list(range(1,EPOCHS+1))
            or any(row["updates"] != STEPS or row["train_count"] != 32*STEPS for row in trace)
            or not all(all(k in row for k in ("raw", "ema")) for row in trace)):
        raise ValueError(f"Unmatched optimizer or evaluation budget: {directory}")
    return report


def values(report):
    a = report["dev"]
    out = dict(a["macro"], joint=report["selection"]["score"])
    out.update({s:a["per_style"][s]["srcc"] for s in WEAK})
    out["weak_mean"] = statistics.mean(out[s] for s in ("Ghibli", "Origami"))
    if report["mode"] == "fr":
        tiers = report["dev_reference_tiers"]
        for s in ("mismatched","degraded"):
            out[s] = tiers["matched_minus_"+s]["matched_preference_win_rate"]
    if not all(math.isfinite(x) for x in out.values()):
        raise ValueError("Nonfinite development metric")
    return out


def mean_metrics(reports):
    rows = [values(r) for r in reports]
    return {k:statistics.mean(r[k] for r in rows) for k in rows[0]}


def improves(mode, candidate, incumbent):
    # Joint improvement and a positive primary or weak-profile gain. Guard
    # the matched source sensitivity and each of the two weakest profiles.
    return (candidate["joint"] > incumbent["joint"]
            and (candidate["srcc"] > incumbent["srcc"] or candidate["weak_mean"] > incumbent["weak_mean"])
            and candidate["srcc"] >= incumbent["srcc"] - .002 and candidate["rmse"] <= incumbent["rmse"] + .002
            and all(candidate[k] >= incumbent[k]-.005 for k in WEAK)
            and (mode == "nr" or all(candidate[k] >= incumbent[k]-.01 for k in ("mismatched", "degraded"))))


def target_met(mode, m, parent):
    if mode == "nr":
        return m["srcc"] >= .890 and m["rmse"] <= .102 and m["Ghibli"] >= .805 and m["Origami"] >= .825
    return (m["srcc"] >= .878 and m["Ghibli"] >= .805 and m["Origami"] >= .825
            and all(m[k] >= parent[k]-.01 for k in ("mismatched", "degraded")))


def choose(mode, tested, incumbent, previous):
    # All arms use the same three initial states and 752 optimizer steps. The
    # frozen 1.2 parent remains eligible when continued training does not help.
    prev_arm, prev = incumbent
    candidates = [(arm, m) for arm, m in tested if improves(mode,m,prev) and improves(mode,m,previous)]
    return max(candidates, key=lambda a:a[1]["joint"]) if candidates else (prev_arm, prev)


class Schedule:
    def __init__(self, args):
        self.a = args
        self.modes = ("nr","fr") if args.mode == "both" else (args.mode,)
        self.out = args.output
        self.results = {}
        self.parent = {}
        self.decisions = {m:{} for m in self.modes}

    def train(self, mode, arm, seed):
        a, root = self.a, self.out
        run = candidate_path(root, mode, arm, seed)
        run.mkdir(parents=True, exist_ok=True)
        # A manually launched first cell may already own this trainer's lock.
        # Wait for that exact cell and then verify or resume it.
        with (run / ".run.lock").open("ab") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if (run / "dev_report.json").exists():
            partial = json.loads((run / "dev_report.json").read_bytes())
            if mode == "nr" or partial["dev_reference_tiers"]["status"] == "complete":
                return check_report(run, mode, seed, arm)
        use384 = arm.size == 384 and a.rgb384_cache
        script = "phase13_cached_train.py" if use384 else "train_style_ablation.py"
        if arm.head == "fresh-narrow":
            script = "phase13_head_control.py"
        cmd = [sys.executable, "-u", str(HERE/script), "--repo", str(a.repo), "--asset-root", str(a.assets),
               "--manifest", str(a.manifest), "--output", str(run), "--workers", str(a.workers),
               "--size", str(arm.size), "--resize-mode", "square",
               "--head", "narrow" if arm.head == "fresh-narrow" else arm.head,
               "--init-checkpoint", str(parent_run(a.parents,mode,seed)/"best.pt"), "--resume"]
        for k,v in protocol_settings(mode,seed).items():
            flag = "--"+k.replace("_","-")
            if isinstance(v,bool):
                if v:
                    cmd.append(flag)
            else:
                cmd.extend([flag,str(v)])
        if arm.size == 256 and a.rgb256_cache:
            cmd.extend(["--rgb-cache", str(a.rgb256_cache)])
        if use384:
            cmd.extend(["--rgb384-cache", str(a.rgb384_cache)])
        if mode == "fr":
            cmd.extend(["--degraded-cache", str(a.degraded_cache)])
        if arm.aux:
            cmd.append("--aux12")
        if arm.weighting == "invvar":
            cmd.append("--inverse-variance")
        if arm.weighting == "noise":
            cmd.extend(["--label-noise",".015"])
        self.status("running", run.name)
        print(f"Starting {run.name}", flush=True)
        with (run/"launch.log").open("ab", buffering=0) as log:
            child = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if child.returncode:
            self.status("failed", run.name)
            raise RuntimeError(f"{run.name} exited {child.returncode}; see its launch.log")
        return check_report(run, mode, seed, arm)

    def status(self, status, candidate=None):
        save_json(self.out / f"phase13_status_{self.a.mode}.json",
                  dict(status=status, candidate=candidate, at_unix=time.time(), decisions=self.decisions))

    def arm(self, mode, arm):
        key = mode,arm
        if key not in self.results:
            self.results[key] = mean_metrics([self.train(mode,arm,s) for s in SEEDS])
        return arm,self.results[key]

    def run(self):
        if digest(self.a.manifest) != MANIFEST:
            raise ValueError("Mismatched train/dev input manifest")
        for mode in self.modes:
            self.parent[mode] = mean_metrics([check_report(parent_run(self.a.parents,mode,s),mode,s) for s in SEEDS])
        for arm in FACTORS:
            for mode in self.modes:
                self.arm(mode,arm)
        for mode in self.modes:
            parent = self.parent[mode]
            control = self.results[mode,Arm()]
            base = (Arm(), control) if improves(mode,control,parent) else (None,parent)
            ranked = [(a,self.results[mode,a]) for a in FACTORS[1:] if improves(mode,self.results[mode,a],control)]
            best = choose(mode,ranked,base,parent)
            self.decisions[mode]["factor"] = best[0].name() if best[0] else "phase12"
            if self.a.stage == "full":
                for stage in ("capacity","labels"):
                    if target_met(mode,best[1],parent):
                        self.decisions[mode][stage] = {"tested":[], "reason":"development targets already met"}
                        continue
                    donor = best[0] or Arm()
                    arms = ([replace(donor,head=h) for h in ("wide","query")] if stage == "capacity" else
                            [replace(donor,weighting=w) for w in ("invvar","noise")])
                    ref = self.arm(mode,donor)[1]
                    head_control = replace(donor,head="fresh-narrow") if stage == "capacity" else None
                    reset = self.arm(mode,head_control)[1] if head_control else None
                    trials = [self.arm(mode,a) for a in arms]
                    eligible = [(a,m) for a,m in trials
                                if improves(mode,m,ref) and (reset is None or improves(mode,m,reset))]
                    best = choose(mode,eligible,best,parent)
                    tested = ([head_control.name()] if head_control else []) + [a.name() for a in arms]
                    self.decisions[mode][stage] = dict(tested=tested,
                        continued_control=donor.name(), selected=best[0].name() if best[0] else "phase12")
            self.decisions[mode]["selected"] = best[0].name() if best[0] else "phase12"
            self.decisions[mode]["target_met"] = target_met(mode,best[1],parent)
            self.decisions[mode]["metrics"] = best[1]
        self.status("complete")
        print(json.dumps(self.decisions, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("repo","assets","manifest","parents","output"):
        p.add_argument("--"+key, type=Path, required=True)
    for key in ("rgb256-cache","rgb384-cache","degraded-cache"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--stage", choices=("factors","full"), default="full")
    p.add_argument("--mode", choices=("both","fr","nr"), default="both")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.mode in ("both","fr") and not args.degraded_cache:
        p.error("FR requires the verified 429-example --degraded-cache")
    for key in ("repo","assets","manifest","parents","output","rgb256_cache","rgb384_cache","degraded_cache"):
        if getattr(args,key):
            setattr(args,key,getattr(args,key).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/".phase13_schedule.lock").open("ab") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        Schedule(args).run()
