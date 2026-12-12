"""Render Phase 2 schedule variants through the frozen A7 pilot."""
import argparse
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys


SCHEDULES = {
    "E1_mild_comp": ((1.45, .85), (.80, 1.15), (.78, .65), (.20, .70), 0),
    "E2_2step_neutral_comp": ((1.40, .85), (.70, 1.20), (.75, .65), (.15, .65), 2),
    "E3_style_preserving_boost": ((1.50, .80), (1., 1.15), (.80, .65), (.20, .70), 0),
    "T2__Early_content_only": ((1.30, 1.), (1., 1.), (.65, .65), (.20, .70), 0),
}
SCHEDULES["T2__E3_style_preserving"] = SCHEDULES["E3_style_preserving_boost"]
DEV_SOURCES = ("kodim03", "kodim13", "kodim23")
HOLDOUT_SOURCES = ("kodim04", "kodim09", "kodim18")
DEV_RATES = ("R_text", "R015", "R055", "R120", "R220")
HOLDOUT_RATES = ("R_text", "R005", "R0075", "R010", "R015", "R020", "R035", "R055",
                 "R080", "R120", "R160", "R220")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a7", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("scheme", choices=SCHEDULES)
    p.add_argument("--t2", type=Path)
    p.add_argument("--holdout-gate", type=Path)
    p.add_argument("--s0-root", type=Path)
    p.add_argument("--wire-overlay", type=Path)
    p.add_argument("--verify-only", action="store_true")
    a, pilot_opts = p.parse_known_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(a.a7 / "receiver"))
    import pilot
    import audit_archive
    from sampler import SCHEMES

    holdout = bool(a.holdout_gate)
    is_t2 = a.scheme.startswith("T2__")
    if is_t2 and (holdout or a.t2 is None or a.t2.resolve().name != "T2_beta25_relaxed"):
        p.error("T2 development runs require --t2 pointing to the frozen T2_beta25_relaxed arm")
    if holdout and json.loads(a.holdout_gate.read_bytes()).get("winner") != a.scheme:
        p.error("Holdout requested for a schedule that did not win the development gate")
    gc, gs, alpha, interval, neutral = SCHEDULES[a.scheme]
    SCHEMES[a.scheme] = replace(SCHEMES["S0_baseline"], content=gc, style=gs, alpha=alpha,
                                  transition=interval, neutral_steps=neutral)
    if not a.verify_only:
        s0 = a.s0_root or a.a7 / ("confirmation" if holdout else "stage1_pilot")
        gate = (s0 / "s0_equivalence.json").read_bytes()
        manifest = (s0 / "S0_baseline/manifest.csv").read_bytes()
        details = json.loads(gate)
        pilot.require(details.get("passed") is True and details.get("rows") == 60
                      and details.get("manifest_sha256") == pilot.sha(manifest), "S0 equivalence receipt mismatch")
        for relative, data in (("s0_equivalence.json", gate), ("S0_baseline/manifest.csv", manifest)):
            path = a.out / relative
            if path.exists():
                pilot.require(path.read_bytes() == data, f"Conflicting S0 evidence: {path}")
            else:
                pilot.atomic(path, data)

    frozen_roster = pilot.roster
    if holdout:
        pilot.SOURCES = HOLDOUT_SOURCES

    def roster(args, sources):
        if holdout:
            wanted = set(product(HOLDOUT_SOURCES, HOLDOUT_RATES, pilot.STYLES))
            result = {}
            for directory, row in audit_archive.archive_rows(args.inputs, Path("/root/cloud-storage")):
                key = tuple(row[k] for k in ("source", "tag", "style"))
                if key in wanted:
                    pilot.require(key not in result, f"Duplicate archive row: {key}")
                    result[key] = directory, row
            pilot.require(set(result) == wanted, f"Missing holdout packets: {sorted(wanted - result.keys())}")
            return result
        result = frozen_roster(args, sources)
        if a.wire_overlay:
            for key, (_, row) in list(result.items()):
                if key[1] == "R_text":
                    result[key] = a.wire_overlay, row
        if is_t2:
            rows = json.loads((a.t2 / "prepared.json").read_bytes())
            replacement = {(r["source"], r["tag"], r["style"]): (a.t2, r) for r in rows}
            pilot.require(len(rows) == 48 and replacement.keys() == {
                key for key in result if key[1] != "R_text"
            }, "Incomplete T2 panel")
            result.update(replacement)
        return result

    pilot.roster = roster
    frozen_sha = pilot.sha
    script = Path(pilot.__file__).read_bytes()
    extension = Path(__file__).read_bytes()
    pilot.sha = lambda blob: frozen_sha(blob + extension) if blob == script else frozen_sha(blob)
    frozen_sample = pilot.sample

    def traced_sample(*args, **kwargs):
        result, trace = frozen_sample(*args, **kwargs)
        trace["extension_sha256"] = sha256(extension).hexdigest()
        return result, trace

    pilot.sample = traced_sample
    sys.argv = [pilot.__file__, "--out", str(a.out), "--scheme", a.scheme, *pilot_opts]
    if a.verify_only:
        sys.argv.append("--verify-only")
    pilot.main()


if __name__ == "__main__":
    main()

