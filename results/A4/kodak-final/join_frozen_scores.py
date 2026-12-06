"""Join the locked intact R03 scores to the original 1,920-row eight-rate metrics by ID and source hashes."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import os


HISTORICAL = "b0ebaa2175c4f1087268b6553c1db13ebc9c550e3e4d5a3bf92cfc6380e78806"
IDENTITY = ("source", "style", "tag", "asset_set", "image_sha256", "reference_sha256")
PREFIXES = ("nr_r03_prediction_", "fr_r03_style_prediction_", "fr_r03_joint_prediction_")
TARGETS = ("nr_r03_target_style_score", "fr_r03_target_style_score", "fr_r03_target_joint_score")


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence differs from its expected hash: {path}")
    return data


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True))


def build(history, frozen, receipt, receipt_sha, source_rows):
    record = json.loads(checked(receipt, receipt_sha))
    lock = json.loads(checked(frozen, record["freeze_sha256"]))
    if record["rows"] != 1920 or record["condition_rows"] != 7680 or lock["status"] != "locked":
        raise ValueError("Expected a locked, complete eight-rate evaluation")
    old = rows(checked(history, HISTORICAL))
    new = rows(checked(source_rows, record["outputs_sha256"]["kodak_intact.csv"]))
    by_id = {row["id"]: row for row in new}
    heads = [p+s for p in PREFIXES for s in lock["styles"]]
    names = heads + ["fr_r03_content_prediction"]
    if (len(old) != 1920 or len(new) != len(by_id) or set(by_id) != {r["id"] for r in old}
            or len(by_id) != 1920 or len(heads) != 30 or len(set(heads)) != 30
            or set(names+list(TARGETS)).intersection(old[0])):
        raise ValueError("Different or duplicate Kodak output roster or score columns")
    for row in old:
        cur = by_id[row["id"]]
        if (any(row[k] != cur[k] for k in IDENTITY) or cur["condition"] != "intact"
                or cur["evaluated_reference_sha256"] != row["reference_sha256"]
                or cur["evaluated_reference_source"] != row["source"] or row["style"] not in lock["styles"]):
            raise ValueError(f"Reference or target mismatch: {row['id']}")
        for name in names:
            number = float(cur[name])
            if not math.isfinite(number) or not 0 <= number <= 1:
                raise ValueError(f"Invalid R03 score: {row['id']} {name}")
            row[name] = cur[name]
        row.update((target, cur[prefix+row["style"]]) for target, prefix in zip(TARGETS, PREFIXES))
    return old


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("history","freeze","inference-receipt","intact","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--receipt-sha256",required=True)
    args = p.parse_args()
    if args.output.resolve() in {v.resolve() for v in (args.history,args.freeze,args.inference_receipt,args.intact)}:
        p.error("Choose a new merged table path")
    records = build(args.history,args.freeze,args.inference_receipt,args.receipt_sha256,args.intact)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=args.output.parent, mode="w", newline="", encoding="utf-8-sig", delete=False) as out:
        tmp = Path(out.name)
        try:
            writer = csv.DictWriter(out,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
            out.flush()
            if args.output.exists():
                if args.output.read_bytes() != tmp.read_bytes():
                    raise ValueError(f"A different merged table already exists: {args.output}")
            else:
                os.link(tmp,args.output)
        finally:
            tmp.unlink(missing_ok=True)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output.name, len(records))


if __name__ == "__main__":
    main()
