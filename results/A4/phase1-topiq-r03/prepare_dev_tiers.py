"""Build or verify the 429 archived Omni dev degraded-reference PNGs for FR scoring.

For byte-identical generation, the tested Pillow 11.3.0 wheel reports zlib
1.3.1.zlib-ng and zlib-ng 2.2.4. Install it in a separate Python 3.11+
environment with: python -m pip install --only-binary=:all: Pillow==11.3.0
Pass --output as --degraded-cache to the R03 trainer's final FR evaluation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from restore_assets import MANIFEST_SHA


def dev_records(repo, manifest):
    sys.path.insert(0, str(repo / "fr-r02"))
    import fr_pairs

    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("The manifest differs from the pinned A4 train/dev roster")
    rows = json.loads(raw)["splits"]["dev"]
    by_id = {r["id"]: r for r in rows}
    if len(rows) != 429 or len(by_id) != 429 or any(r["training_split"] != "dev" for r in rows):
        raise ValueError("Expected exactly 429 unique dev images")
    archive = repo / "results/A3/joint-topiq-fr"
    if not (archive / "dev_pairs.csv").is_file():
        archive = repo / "fr-r02/archive"  # Identical pinned bytes in the portable bundle.
    table = fr_pairs.archive_bytes(archive, "dev_pairs.csv")
    pairs = list(csv.DictReader(io.StringIO(table.decode("utf-8-sig"), newline=""), strict=True))
    if len(pairs) != len(rows) or {p["id"] for p in pairs} != by_id.keys():
        raise ValueError("Archived dev references do not exactly cover the dev roster")
    records = []
    for pair in pairs:
        row = by_id[pair["id"]]
        wrong = by_id[pair["mismatched_ref_id"]]
        content = tuple(float(pair[f"{tier}_c"]) for tier in fr_pairs.TIERS)
        if (row["group"] != pair["group"] or row["target_sha256"] != pair["target_sha256"]
                or row["reference_sha256"] != pair["matched_ref_sha256"]
                or wrong["group"] != pair["mismatched_ref_group"] or wrong["group"] == row["group"]
                or wrong["reference_sha256"] != pair["mismatched_ref_sha256"]
                or not all(math.isfinite(c) and 0 <= c <= 1 for c in content)):
            raise ValueError(f"Dev image and archived reference identities differ for {row['id']}")
        records.append(fr_pairs.PairRecord(
            row["id"], row["group"], row["target_path"], row["target_sha256"],
            row["reference_path"], row["reference_sha256"], wrong["reference_path"], wrong["reference_sha256"],
            wrong["id"], int(pair["variant"]), pair["degraded_ref_png_sha256"], content, tuple(row["scores"])))
    if len({r.degraded_png_sha256 for r in records}) != len(records):
        raise ValueError("The archived 429 dev rows must have 429 distinct degraded PNG hashes")
    return records, archive / "dev_pairs.csv"


def prepare(records, root, directory, workers, verify_only):
    from fr_pairs import FRPairs, check_png

    missing = [r for r in records if not (directory / f"{r.degraded_png_sha256}.png").is_file()]
    if missing and verify_only:
        raise FileNotFoundError(f"{len(missing)} archived dev PNGs missing, including {missing[0].id}")
    if missing:
        if root is None:
            raise ValueError("Pass --asset-root to generate missing dev references")
        # Detect an incompatible PNG encoder before starting the parallel batch.
        try:
            FRPairs(missing[:1], root, degraded_cache=directory).materialize_degraded(workers=1)
            if len(missing) > 1:
                FRPairs(missing[1:], root, degraded_cache=directory).materialize_degraded(workers=workers)
        except ValueError as exc:
            if "Archived degraded PNG SHA-256 mismatch" in str(exc):
                raise RuntimeError(f"{exc}. Use the Pillow 11.3.0 binary wheel with zlib-ng 2.2.4") from exc
            raise

    def verify(record):
        check_png(directory / f"{record.degraded_png_sha256}.png", record.degraded_png_sha256)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(verify, records):
            pass
    return len(missing)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--asset-root", type=Path, help="root containing the original Omni PNG paths")
    p.add_argument("--output", type=Path, required=True, help="SHA-addressed degraded PNG cache")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify-only", action="store_true", help="check all 429 cached bytes without generating images")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    repo = args.repo.resolve(strict=True)
    records, archive = dev_records(repo, args.manifest)
    output = args.output.resolve()
    made = prepare(records, args.asset_root, output, args.workers, args.verify_only)
    from PIL import Image
    from fr_pairs import ARCHIVE_SHA256
    hashes = sorted(r.degraded_png_sha256 for r in records)
    receipt = dict(split="dev", expected=len(records), verified=len(hashes), generated=made, reused=len(hashes) - made,
                   manifest_sha256=MANIFEST_SHA, pair_table=str(archive.relative_to(repo)),
                   dev_pairs_sha256=ARCHIVE_SHA256["dev_pairs.csv"],
                   sorted_sha256_list_digest=hashlib.sha256(("\n".join(hashes) + "\n").encode()).hexdigest(),
                   runtime_pillow=Image.__version__, runtime_png_zlib=getattr(Image.core, "zlib_version", None),
                   runtime_zlib_ng=getattr(Image.core, "zlib_ng_version", None))
    if not args.verify_only:
        with NamedTemporaryFile("w", dir=output, suffix=".part", delete=False, encoding="utf-8") as stream:
            staged = Path(stream.name)
            try:
                json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.close()
                staged.replace(output / "dev_tiers_receipt.json")
            finally:
                staged.unlink(missing_ok=True)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
