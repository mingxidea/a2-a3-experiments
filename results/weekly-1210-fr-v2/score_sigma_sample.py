"""Run one frozen backend batch for matched sigma images."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from review_v2 import load, sha, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cloud", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source", default="kodim03")
    p.add_argument("--rate", default="R015")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "results/A7/ultralow-efficiency"))
    import score_local_backends as backend

    styles = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
    variants = ("A3R5_sigma085", "A3R5_sigma090")
    ref = root / "experiments/kodak_style_routes/full24/input/sources" / f"{a.source}.png"
    pinned = load(root / "work/weekly-1210-fr/upstream/stage1_pilot/S0_baseline/scores.csv")
    common_hash = sha(ref)
    recorded = {r["reference_sha256"] for r in pinned if r["source"] == a.source}
    if recorded != {common_hash}:
        raise ValueError("Source differs from archived S0 reference")
    audit = {(r["source"], r["tag"], r["style"]): r for r in
             json.loads(Path(__file__).with_name("a3r5-wire-audit.json").read_text())}
    expected_sha = {}
    rows = []
    for scheme in variants:
        for style in styles:
            image = a.cloud / "hybrid" / scheme / f"{a.source}-{a.rate}" / f"{style}.png"
            receipt = json.loads(image.with_suffix(".json").read_bytes())
            wire = audit[a.source, a.rate, style]
            identifier = f"{scheme}/{a.source}/{a.rate}/{style}"
            png_sha = sha(image)
            if (receipt["output_sha256"] != png_sha or receipt["scheme"] != scheme
                    or receipt["stream_sha256"] != wire["stream_sha256"]):
                raise ValueError(f"Reconstruction/physical stream evidence differs: {image}")
            expected_sha[identifier] = png_sha
            rows.append(dict(id=identifier, source=a.source, tag=a.rate, style=style,
                             image=str(image.resolve()), image_sha256=png_sha,
                             reference=str(ref.resolve()), reference_sha256=common_hash))
    a.out.mkdir(parents=True, exist_ok=True)
    inventory = a.out / "inputs.csv"
    scored = a.out / "scores.csv"
    write(inventory, rows)

    # Same physical source/rate/style appears once per sigma. Retain true metadata and
    # the original backend path/hash checks. Allow only the eight known scheme-qualified IDs.
    def inventory_both(args):
        submitted = backend.read_csv(args.input)
        keys = {r["id"] for r in submitted}
        if len(submitted) != len(expected_sha) or keys != expected_sha.keys():
            raise ValueError("Unexpected mixed-sigma panel")
        absolute = []
        for row in submitted:
            mapped = dict(row)
            for role in ("image", "reference"):
                path = (args.asset_root / row[role]).resolve(strict=True)
                if not path.is_relative_to(args.asset_root) or backend.sha(path) != row[f"{role}_sha256"]:
                    raise ValueError(f"{role} changed: {path}")
                mapped[role] = str(path)
            if mapped["image_sha256"] != expected_sha[mapped["id"]]:
                raise ValueError("Unexpected scored PNG")
            absolute.append(mapped)
        return submitted, absolute

    receipt = a.out / "official_nr_receipt.json"
    cached = json.loads(receipt.read_bytes()) if receipt.is_file() and scored.is_file() else {}
    if not (cached.get("inputs_sha256") == sha(inventory) and scored.is_file() and
            cached.get("points_sha256") == sha(scored)):
        backend.inventory = inventory_both
        sys.argv = [str(Path(backend.__file__)), "--input", str(inventory), "--asset-root", str(root),
                    "--output", str(scored), "--batch-size", "8", "--device", a.device]
        backend.run(backend.parse_args())
    checked = json.loads(receipt.read_bytes())
    if checked["inputs_sha256"] != sha(inventory) or checked["points_sha256"] != sha(scored):
        raise ValueError("Frozen score receipt differs")
    index = {tuple(r["id"].split("/")[::3]): r for r in load(scored)}
    fields = ("nr_r03_target_style_score", "csd_top1", "target_rank_cpu", "official_topiq_nr_cpu", "liqe_cpu")
    pairs = []
    for style in styles:
        low, high = (index[s, style] for s in variants)
        record = dict(source=a.source, tag=a.rate, style=style, reference_sha256=common_hash,
                      image_sha256_085=low["image_sha256"], image_sha256_090=high["image_sha256"])
        for m in fields:
            record.update({f"{m}_085": low[m], f"{m}_090": high[m],
                           f"{m}_090_minus_085": float(high[m]) - float(low[m])})
        pairs.append(record)
    write(a.out / "small-sigma-frozen-pairs.csv", pairs)
    print(f"Scored {len(pairs)} matched pairs", flush=True)


if __name__ == "__main__":
    main()
