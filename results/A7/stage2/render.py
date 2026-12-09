"""Render a completed Stage 2 arm using the unchanged S0-verified pilot receiver."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"receiver"))
import pilot
from packets import require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm-root",type=Path,required=True,help="Training arm containing prepared.json")
    p.add_argument("--scheme",choices=pilot.SCHEMES,required=True)
    p.add_argument("--stage1",type=Path,default=Path("/root/a7/stage1_pilot"))
    p.add_argument("--verify-only",action="store_true")
    a = p.parse_args()
    arm = a.arm_root.resolve()
    require(arm.name in ("T1_beta25_80s","T2_beta25_relaxed"),"Unknown training arm")
    require(arm.is_relative_to(a.stage1.resolve().parent) and not arm.is_relative_to(a.stage1.resolve()),
            "Stage 2 output must be separate from Stage 1 in the A7 working directory")
    gate = json.loads((a.stage1/"stage1_gate_comparison.json").read_bytes())
    require(gate["next_stage"] == 2 and gate["rows"] == 360,"Stage 2 was not triggered")
    require(a.scheme in ("S0_baseline",gate["stage2_schedule"]),"Schedule not selected by Stage 1")
    rows = json.loads((arm/"prepared.json").read_bytes())
    replacements = {(r["source"],r["tag"],r["style"]):(arm,r) for r in rows}
    expected = {(s,t,st) for s in pilot.SOURCES for t in pilot.TAGS if t!="R_text" for st in pilot.STYLES}
    require(len(rows)==48 and set(replacements)==expected,"Incomplete Stage 2 wire grid")

    # Delegate all physical checks, denoising, receipts and recovery to the
    # exact Stage 1 receiver. Keep its R_text packets as matched anchors.
    original = pilot.roster
    def roster(args, registry_sources):
        old = original(args,registry_sources)
        old.update(replacements)
        args.out = arm/"render"
        return old

    label = f"{arm.name}__{a.scheme}"
    pilot.roster = roster
    pilot.SCHEMES[label] = pilot.SCHEMES[a.scheme]
    sys.argv = [pilot.__file__, "--out",str(a.stage1),"--scheme",label]
    if a.verify_only:
        sys.argv.append("--verify-only")
    pilot.main()


if __name__=="__main__":
    main()
