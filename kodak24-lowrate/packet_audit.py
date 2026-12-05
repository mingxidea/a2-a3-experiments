"""Independently decode one content frame per Kodak source and operating point."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np


def audit(fit_root, inventory, unpack):
    grouped = defaultdict(list)
    for row in json.loads(inventory.read_bytes()):
        grouped[row["source"], row["tag"]].append(row)
    if len(grouped) != 96:
        raise ValueError(f"Expected 96 source/rate groups in {inventory}")
    records = []
    for (source, tag), rows in sorted(grouped.items()):
        if len(rows) != 10 or len({r["style"] for r in rows}) != 10:
            raise ValueError(f"Incomplete styles for {source} {tag}")
        folder = fit_root / f"{source}-{tag}"
        frame = (folder / "content.bin").read_bytes()
        checksum = hashlib.sha256(frame).hexdigest()
        magic, header_len, cdf_len = struct.unpack_from("<4sHH", frame)
        payload = len(frame) - 8 - header_len - cdf_len - 32
        if magic != b"A3R3" or payload < 8:
            raise ValueError(f"Invalid A3R3 frame for {source} {tag}")
        _, decoded = unpack(frame)
        reference = np.load(folder / "reference.npy", allow_pickle=False)
        if reference.shape != (32768,) or not np.array_equal(decoded, reference):
            raise ValueError(f"Independent decode differs for {source} {tag}")
        theta_sha = hashlib.sha256(decoded.tobytes()).hexdigest()
        for row in rows:
            stored = len(frame) + row["content_envelope_bytes"] + row["style_request_bytes"]
            if (row["content_frame_sha256"] != checksum or row["theta_sha256"] != theta_sha
                    or row["installed_bytes"] != stored or row["content_frame_bytes"] != len(frame)
                    or stored * 8 > row["source_pixels"] * row["target_bpp"]):
                raise ValueError(f"Delivered packet differs for {source} {tag} {row['style']}")
        records.append(dict(source=source, tag=tag, installed_bytes=rows[0]["installed_bytes"],
                            content_bytes=len(frame), header_bytes=header_len, cdf_bytes=cdf_len,
                            rans_payload_bytes=payload, nonzero_coefficients=int(np.count_nonzero(decoded)),
                            coefficients=decoded.size, max_abs_error=0, content_sha256=checksum))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-root", "old-root", "old-inventory", "new10-code", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.new10_code.resolve(strict=True)))
    import render_new10

    render_new10.codec.initialize()
    records = audit(args.old_root / "fit", args.old_inventory, render_new10.unpack)
    records += audit(args.new_root / "fit", args.new_root / "render/rows.json", render_new10.unpack)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(f"Verified {len(records)} decoded frames for {len(records) * 10} received outputs.")


if __name__ == "__main__":
    main()
