"""Test the optimizer-update budget when the 24-epoch three-seed screen misses a gate."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

from run_phase1 import MODES, SEEDS, read_verified, save


def run(seed, mode, family, parent_run, args):
    spec = json.loads((parent_run / "protocol.json").read_bytes())
    name = f"{family}-e98-s{seed}"
    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("train_style_r03.py")),
           "--repo", str(args.repo), "--asset-root", str(args.assets), "--manifest", str(args.manifest),
           "--rgb-cache", str(args.rgb_cache), "--output", str(out), "--workers", str(args.workers),
           "--seed", str(seed), "--epochs", "98", "--no-dev-tiers", "--resume"]
    for key in ("mode", "variant", "gate_init", "batch_size", "eval_batch_size", "patience",
                "precision", "head_lr", "plcc_weight", "rank_loss", "plcc_queue_size", "reference_rank_weight"):
        cmd.extend(["--"+key.replace("_","-"), str(spec[key])])
    for flag in ("crop", "no_flip"):
        if spec[flag]:
            cmd.append("--"+flag.replace("_","-"))
    if spec["mode"] != mode or spec["batch_size"] != 32 or spec["variant"] != "post-attention":
        raise ValueError("98 epochs is a matched update-budget control for the 256px batch-32 post-attention run")
    with (out/"launch.log").open("ab") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = read_verified(out)
    return {"run": name, "dev": report["dev"]["macro"], "selection": report["selection"]["score"],
            "reference_win": (report.get("ref_mismatch") or {}).get("matched_preference_win_rate"),
            "completed_epochs": len(json.loads((out/"dev_trace.json").read_bytes()))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("repo","assets","manifest","rgb-cache","runs","output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sweep = json.loads((args.runs / "sweep.json").read_bytes())
    evidence = {}
    for mode in MODES:
        if sweep["gate"][mode]["phase1_1"]:
            continue
        name = sweep["selection"]["post_attention"][mode]
        family = name.rsplit("-s",1)[0]
        initial = read_verified(args.runs/name)
        primary = run(SEEDS[0],mode,family,args.runs/name,args)
        ref = initial["dev"]["macro"]
        # Replication is fixed prospectively by a Pareto improvement on the two user-facing axes.
        repeat = primary["dev"]["srcc"] > ref["srcc"] and primary["dev"]["rmse"] <= ref["rmse"]
        result = [primary]
        evidence[mode] = {"baseline": name, "baseline_metrics":ref, "primary_pareto_improved":repeat,
                          "runs":result, "maximum_updates":98*47, "legacy_NR_b8_maximum_updates":24*192}
        save(args.output/"budget_decision.json", evidence)
        if repeat:
            for seed in SEEDS[1:]:
                result.append(run(seed,mode,family,args.runs/name,args))
                save(args.output/"budget_decision.json", evidence)
            evidence[mode]["mean"] = {k:statistics.mean(x["dev"][k] for x in result) for k in ref}
        save(args.output/"budget_decision.json", evidence)


if __name__ == "__main__":
    main()
