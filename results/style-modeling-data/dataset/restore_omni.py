"""Restore indexed source images and validate the release's exact bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "dev", "selection", "test")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def correct(path, digest, size):
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest


def restore(info, root, mirror, verify_only):
    relative, url, digest, size = info
    output = root / relative
    if correct(output, digest, size):
        return "verified"
    if verify_only:
        raise ValueError(f"Missing or invalid local asset: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    try:
        if mirror:
            source = mirror / relative
            if not correct(source, digest, size):
                raise ValueError(f"Missing or invalid mirror asset: {source}")
            shutil.copyfile(source, temporary)
        else:
            request = Request(url, headers={"User-Agent": "style-modeling-data/1.0"})
            with urlopen(request, timeout=45) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        if not correct(temporary, digest, size):
            raise ValueError(f"SHA-256 or byte count mismatch: {relative}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return "restored"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("omni", "coco-reference"), default="omni")
    parser.add_argument("--asset-root", type=Path, default=HERE,
                        help="Directory in which indexed relative paths will be restored or verified")
    parser.add_argument("--mirror", type=Path, help="Copy verified assets from an existing workspace")
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--role", choices=("target", "reference"), action="append")
    parser.add_argument("--limit", type=int, help="Limit pair rows for a smoke check")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    assets = {}
    if args.dataset == "coco-reference":
        if args.split or args.role:
            parser.error("--split and --role apply to OmniConsistency")
        with (HERE / "training/receiver-coco-reference-index.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))[:args.limit]
        for row in rows:
            assets[row["path"]] = row["path"], row["url"], row["sha256"], int(row["bytes"])
    else:
        with (HERE / "omni/image-index.csv").open(encoding="utf-8", newline="") as stream:
            rows = [row for row in csv.DictReader(stream)
                    if row["training_split"] in (args.split or SPLITS)][:args.limit]
        for row in rows:
            for role in args.role or ("target", "reference"):
                path = row[role + "_path"]
                asset = path, row[role + "_url"], row[role + "_sha256"], int(row[role + "_bytes"])
                if path in assets and assets[path] != asset:
                    raise ValueError(f"Inconsistent index entries for {path}")
                assets[path] = asset
    counts = {"restored": 0, "verified": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(restore, item, args.asset_root, args.mirror, args.verify_only): item[0]
                   for item in assets.values()}
        for number, future in enumerate(as_completed(futures), start=1):
            try:
                counts[future.result()] += 1
            except Exception as error:
                counts["failed"] += 1
                print(f"{futures[future]}: {error}", flush=True)
            if number % 100 == 0:
                print(f"{number}/{len(futures)} assets checked", flush=True)
    print(f"{args.dataset}: {len(rows)} index rows / {len(assets)} paths: {counts}")
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
