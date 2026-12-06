"""Restore checksum-verified A4 weights from the release ZIPs into a project checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


def stream(source, dest=None):
    result = hashlib.sha256()
    for block in iter(lambda: source.read(4 << 20), b""):
        result.update(block)
        if dest is not None:
            dest.write(block)
    return result.hexdigest()


def sha(path):
    with path.open("rb") as source:
        return stream(source)


def restore(archive_dir, repo, spec):
    repo = repo.resolve(strict=True)
    archive = archive_dir / spec["name"]
    if archive.name != spec["name"] or archive.stat().st_size != spec["bytes"] or sha(archive) != spec["sha256"]:
        raise ValueError(f"Release ZIP does not match the manifest: {archive}")
    expected = {m["path"]:m for m in spec["members"]}
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(expected) or set(names) != set(expected):
            raise ValueError(f"Unexpected members: {archive}")
        for name, record in expected.items():
            relative = Path(name)
            if relative.parts[:2] != ("results", "A4") or ".." in relative.parts or relative.suffix != ".pt":
                raise ValueError(f"Invalid checkpoint path: {name}")
            dest = (repo / relative).resolve()
            if repo not in dest.parents or bundle.getinfo(name).file_size != record["bytes"]:
                raise ValueError(f"Unexpected checkpoint: {name}")
            if dest.exists():
                if dest.stat().st_size != record["bytes"] or sha(dest) != record["sha256"]:
                    raise ValueError(f"A different file already exists: {dest}")
                print("Verified", name)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, prefix=".a4-weight-", delete=False) as temp:
                partial = Path(temp.name)
                try:
                    with bundle.open(name) as source:
                        if stream(source, temp) != record["sha256"]:
                            raise ValueError(f"Checkpoint SHA mismatch: {name}")
                    temp.flush()
                    # A concurrent restore can only publish a complete file, and existing files are preserved.
                    try:
                        os.link(partial, dest)
                    except FileExistsError:
                        if sha(dest) != record["sha256"]:
                            raise ValueError(f"Conflicting concurrent checkpoint: {dest}")
                finally:
                    partial.unlink(missing_ok=True)
            print("Restored", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    for item in json.loads(args.manifest.read_bytes())["archives"]:
        restore(args.archive_dir, args.repo, item)
