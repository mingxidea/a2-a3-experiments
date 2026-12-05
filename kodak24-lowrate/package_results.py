"""Archive the verified images, delivered packets, fitting records and paired evaluations."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output ZIP")
    root = args.run.resolve(strict=True)
    generation = root / "results"
    inventory = generation / "render/rows.json"
    evaluation = root / "evaluation"
    if not (evaluation / "rate-gains/adjacent_intervals.csv").is_file():
        raise ValueError("The full evaluation is still pending")
    rows = json.loads(inventory.read_bytes())
    counts = Counter(row["tag"] for row in rows)
    if counts != dict.fromkeys(("R015", "R035", "R080", "R220"), 240):
        raise ValueError(f"Incomplete grid: {counts}")
    artifacts = {}

    def add(path, name, digest=None):
        existing = artifacts.setdefault(name, (path, digest))
        if existing != (path, digest):
            raise ValueError(f"Conflicting archive path: {name}")

    for row in rows:
        for key in ("image", "receipt", "stream", "first_use_stream", "reference"):
            path = (generation / row[key]).resolve(strict=True)
            add(path, (Path("results") / path.relative_to(generation)).as_posix(), row[f"{key}_sha256"])
        for name in ("content.bin", "training.json", "reference.npy"):
            relative = Path("fit") / f"{row['source']}-{row['tag']}" / name
            digest = row["content_frame_sha256"] if name == "content.bin" else None
            add(generation / relative, (Path("results") / relative).as_posix(), digest)
    add(inventory, "results/render/rows.json")
    add(root / "run-protocol.json", "provenance/run-protocol.json")
    example = root / "preview/kodim03-vector.png"
    if example.is_file():
        add(example, "preview/kodim03-vector.png")
    for path in sorted((root / "code").iterdir()):
        if path.is_file() and path.suffix in {".py", ".sh"}:
            add(path, f"provenance/generation/{path.name}")
    for path in sorted((root / "scoring-inputs/kodak24-lowrate").glob("*.py")):
        add(path, f"provenance/scoring/{path.name}")
    for path in sorted(evaluation.rglob("*")):
        if path.is_file():
            add(path, path.relative_to(root).as_posix())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, prefix=".bundle-", delete=False) as temp:
        staged = Path(temp.name)
    try:
        with ZipFile(staged, "w", allowZip64=True) as archive:
            for name, (path, digest) in sorted(artifacts.items()):
                if digest is not None:
                    with path.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                            raise ValueError(f"Asset digest differs: {name}")
                method = ZIP_STORED if path.suffix.lower() in {".png", ".bin"} else ZIP_DEFLATED
                archive.write(path, name, compress_type=method)
        with ZipFile(staged) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"ZIP verification failed: {bad}")
        with staged.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        os.link(staged, args.output)
        print(f"{sha}  {args.output.name}")
    finally:
        staged.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
