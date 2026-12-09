"""Decode the physical installed and first-use wire streams for every baseline cell."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from packets import require, verified_stream
from pilot import atomic, csv_bytes, readcsv

TAGS = ("R_text", "R005", "R0075", "R010", "R015", "R020", "R035", "R055", "R080", "R120", "R160", "R220")
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli")
SOURCES = tuple(f"kodim{i:02}" for i in range(1,25))


def archive_rows(inputs, cloud):
    new = cloud / "A3-kodak24-lowrate-20261205/results"
    old = cloud / "A3-kodak24-new10-20261203"
    for root, phase in ((new,"render"),(old,"stage-1a"),(old,"stage-1b")):
        for row in json.loads((root / phase / "prepared.json").read_bytes()):
            yield root, row
    for row in readcsv(inputs / "a3_ultralow_points.csv"):
        row["stream"] = f"wire/{row['key']}/{row['style']}.installed.bin"
        row["first_use_stream"] = f"wire/{row['key']}/{row['style']}.first-use.bin"
        row["reference_npy"] = f"assets/fit/{row['key']}/reference.npy"
        for field in ("installed_bytes","first_use_bytes"):
            row[field] = int(row[field])
        for field in ("bpp","first_use_bpp"):
            row[field] = float(row[field])
        yield inputs, row


def audit(work, cloud):
    inputs = work / "inputs"
    a2 = cloud / "A2-kodak24"
    sys.path.extend([str(inputs), str(a2)])
    import codec_a3r4
    import wire

    codec_a3r4.initialize()
    rx = a2 / "received"
    registry = {r["id"]:r for r in json.loads((rx/"manifest.json").read_text())["styles"]}
    rows = []
    seen = set()
    for root, row in archive_rows(inputs,cloud):
        key = tuple(row[k] for k in ("source","tag","style"))
        require(key not in seen, f"Duplicate packet: {key}")
        reference = root / row.get("reference_npy", f"fit/{row['key']}/reference.npy")
        require(reference.is_file(), f"Missing independent vector: {reference}")
        _, _, info = verified_stream(codec_a3r4,wire,registry,rx,root,row)
        rows.append(dict(source=key[0],tag=key[1],style=key[2],**info))
        seen.add(key)
    require(seen==set(itertools.product(SOURCES,TAGS,STYLES)), "Incomplete packet grid")
    atomic(work / "stage0/wire_audit_12rate.csv",csv_bytes(rows))
    print(f"Verified {len(rows)} installed/first-use pairs, including independent reference vectors.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path("/root/a7"))
    p.add_argument("--cloud",type=Path,default=Path("/root/cloud-storage"))
    args=p.parse_args()
    audit(args.work,args.cloud)
