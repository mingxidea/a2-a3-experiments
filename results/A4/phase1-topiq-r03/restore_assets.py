"""Restore only the byte-pinned A4 train/dev PNGs, with one request per unique SHA."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


MANIFEST_SHA = "a055b77732363a302dd59942ffc46dc33814d4228dc80cf56487f1e60e9f4403"


def load_assets(manifest):
    payload = manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA:
        raise ValueError("The manifest differs from the verified A4 train/dev input")
    splits = json.loads(payload)["splits"]
    if set(splits) != {"train", "dev"}:
        raise ValueError("Expected train and dev only")
    assets = {}
    for rows in splits.values():
        for row in rows:
            for role in ("target", "reference"):
                digest = row[role + "_sha256"]
                path = Path(row[role + "_path"])
                size = row[role + "_bytes"]
                url = row[role + "_url"]
                entry = assets.setdefault(digest, (size, url, []))
                if path.is_absolute() or ".." in path.parts or size != entry[0]:
                    raise ValueError(f"Invalid asset {path}")
                entry[2].append(path)
    return assets


def valid(path, expected, size):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == expected


def restore(root, digest, asset, mirror):
    size, original, paths = asset
    paths = list(dict.fromkeys(root / path for path in paths))
    primary = paths[0]
    primary.parent.mkdir(parents=True, exist_ok=True)
    if not valid(primary, digest, size):
        partial = primary.with_suffix(".a4-part")
        alternate = "https://" + mirror + urlsplit(original).path
        for attempt in range(6):
            try:
                url = alternate if attempt % 2 == 0 else original
                request = Request(url, headers={"User-Agent": "Style-TOPIQ-A4/1.0"})
                with urlopen(request, timeout=35) as response, partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle, 1 << 18)
                if not valid(partial, digest, size):
                    raise ValueError(f"SHA-256 mismatch for {paths[0]}")
                partial.replace(primary)
                break
            except (OSError, ValueError) as err:
                if attempt == 5:
                    raise RuntimeError(f"{primary}: {err}") from err
                time.sleep(min(attempt + 1, 4))
    for duplicate in paths[1:]:
        duplicate.parent.mkdir(parents=True, exist_ok=True)
        if duplicate.exists():
            if not os.path.samefile(duplicate, primary) and not valid(duplicate, digest, size):
                raise ValueError(f"Existing duplicate differs from manifest: {duplicate}")
        else:
            os.link(primary, duplicate)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--mirror", default="hf-mirror.com")
    args = parser.parse_args()
    assets = load_assets(args.manifest)
    count = len(assets)
    print(f"{count} SHA-256 objects; {sum(v[0] for v in assets.values())} unique bytes", flush=True)
    total = 0
    errors = []
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(restore, args.root, key, asset, args.mirror): key for key, asset in assets.items()}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                total += future.result()
            except Exception as err:
                errors.append((futures[future], str(err)))
                print(f"FAILED {errors[-1]}", flush=True)
            if n % 100 == 0 or n == count:
                print(f"{n}/{count} SHA objects, verified {total/1e9:.3f} GB, {time.monotonic()-start:.0f}s", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} failed; rerun to retry only missing data")


if __name__ == "__main__":
    main()
