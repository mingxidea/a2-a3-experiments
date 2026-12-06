"""Replicate the selected mid-bridge setting from the matching post-attention seed."""
import argparse
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import statistics

from run_phase1 import Candidate, MODES, SEEDS, Schedule, read_verified, save


def from_protocol(path):
    cfg=json.loads((path/"protocol.json").read_bytes())
    return Candidate(mode=cfg["mode"], weight=cfg["plcc_weight"], queue=cfg["plcc_queue_size"],
                     rank=cfg["rank_loss"], crop=cfg["crop"], variant=cfg["variant"],
                     ref_weight=cfg["reference_rank_weight"], seed=cfg["seed"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("repo","assets","manifest","rgb-cache","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    root=args.output=args.output.resolve()
    with (root/".scheduler.lock").open("ab") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        sched=Schedule(args)
        sched.record=json.loads((root/"sweep.json").read_bytes())
        if not all(m in sched.record["gate"] for m in MODES):
            raise ValueError("The three-seed base sweep has not finished")
        confirmation={}
        for mode in MODES:
            base=from_protocol(root/sched.record["selection"]["post_attention"][mode])
            selected=sched.record["selection"].get(mode+"_bridge_seed20")
            matched_only=replace(base,variant="mid-bridge")
            diagnostic=False
            if not selected and mode=="fr":
                ref_trial=replace(matched_only,ref_weight=.05)
                plain=read_verified(root/matched_only.name())
                ranked=read_verified(root/ref_trial.name())
                diagnostic=(ranked["dev"]["macro"]["srcc"] >= .87313754 and
                            ranked["dev"]["macro"]["srcc"] >= plain["dev"]["macro"]["srcc"]-.002 and
                            ranked["ref_mismatch"]["matched_preference_win_rate"] >
                            plain["ref_mismatch"]["matched_preference_win_rate"])
                if diagnostic:
                    selected=ref_trial.name()
            if not selected:
                confirmation[mode]={"primary_eligible":False}
                continue
            candidate=from_protocol(root/selected)
            cfg=json.loads((root/selected/"protocol.json").read_bytes())
            args.precision,args.eval_batch,args.batch_size=cfg["precision"],cfg["eval_batch_size"],cfg["batch_size"]
            results=[read_verified(root/selected)]
            for seed in SEEDS[1:]:
                if mode=="fr" and candidate.ref_weight:
                    sched.run(replace(matched_only,seed=seed),replace(base,seed=seed))
                results.append(sched.run(replace(candidate,seed=seed),replace(base,seed=seed)))
            mean={k:statistics.mean(r["dev"]["macro"][k] for r in results) for k in ("srcc","plcc","rmse")}
            base_mean=sched.record["gate"][mode]["three_seed_mean"]
            ref_win=statistics.mean(r["ref_mismatch"]["matched_preference_win_rate"] for r in results) if mode=="fr" else None
            eligible=(mean["srcc"] >= .878 and ref_win > .49580419 if mode=="fr" else
                      mean["srcc"]>base_mean["srcc"] and mean["rmse"]<base_mean["rmse"])
            confirmation[mode]={"primary_eligible":not diagnostic,"diagnostic_replication":diagnostic,
                                "three_seed_gate":eligible,"mean":mean,
                                "correct_ref_mean":ref_win,"runs":[replace(candidate,seed=s).name() for s in SEEDS]}
        sched.record["bridge_confirmation"]=confirmation
        save(root/"sweep.json",sched.record)
        save(root/"status.json",{"state":"complete","stage":"bridge-confirmation"})


if __name__=="__main__":
    main()
