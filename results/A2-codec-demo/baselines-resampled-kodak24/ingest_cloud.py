"""Validate and install the cloud CompressAI return with original receipts intact."""
import argparse
import json
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from kodak24 import from_json, grid, sha

FILE_PATTERN = re.compile(r"learned/(?:mbt2018|cheng2020-anchor)_resampled/s(?:0\.25|0\.50|0\.75)_q[1-3]/kodim[0-9]{2}\.(?:bin|png|json)")
DIRECTORY_PATTERN = re.compile(r"learned(?:/(?:mbt2018|cheng2020-anchor)_resampled(?:/s(?:0\.25|0\.50|0\.75)_q[1-3])?)?")


def ingest(data):
    package = data / "learned-return.tar.gz"
    expected_hash = (data / "learned-return.sha256").read_text(encoding="utf-8").split()[0].lower()
    if sha(package) != expected_hash:
        raise ValueError("Cloud return SHA-256 mismatch or transfer still running.")
    workspace = data / "cloud-validated"
    workspace.mkdir(exist_ok=True)
    with tarfile.open(package, mode="r:gz") as archive:
        unique = set()
        for item in archive.getmembers():
            name = PurePosixPath(item.name).as_posix()
            if item.isdir() and DIRECTORY_PATTERN.fullmatch(name):
                continue
            if not item.isfile() or name in unique or not (name == "learned-new.json" or FILE_PATTERN.fullmatch(name)):
                raise ValueError(f"Invalid tar member {name!r}")
            unique.add(name)
        files = {str(PurePosixPath("learned", codec, setting, source)) + ext
                 for source, codec, setting in grid() if "vtm" not in codec
                 and source not in ("kodim03", "kodim13", "kodim23")
                 for ext in (".png", ".bin", ".json")}
        if unique != files | {"learned-new.json"}:
            raise ValueError(f"Expected all {len(files)} point files and a manifest, found {len(unique)} files")
        for item in archive.getmembers():
            if item.isfile():
                output = workspace / item.name
                if not output.resolve().is_relative_to(workspace.resolve()):
                    raise ValueError(f"Unsafe extraction path {output}")
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as source, output.open("wb") as target:
                    shutil.copyfileobj(source, target)
    rows = from_json(workspace / "learned-new.json")
    assert len(rows) == len({(r["source"], r["codec"], r["setting"]) for r in rows}) == 294
    for row in rows:
        prefix = workspace / "learned" / row["codec"] / row["setting"] / row["source"]
        assert from_json(prefix.with_suffix(".json")) == row
        assert sha(prefix.with_suffix(".bin")) == row["bitstream_sha256"]
        assert sha(prefix.with_suffix(".png")) == row["sha256"]
    archive_existing = data / "windows-probe-before-cloud"
    receipt_path = data / "learned-cloud-install.json"
    first_install = not receipt_path.is_file()
    saved = [] if first_install else from_json(receipt_path)["windows_probe_binaries_saved"]
    for name in sorted(files):
        source, destination = workspace / name, data / name
        if destination.exists() and first_install and destination.suffix == ".bin":
            backup = archive_existing / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists():
                assert sha(backup) == sha(destination)
            else:
                shutil.copyfile(destination, backup)
            saved.append(dict(path=name, sha256=sha(backup), byte_identical_to_cloud=sha(backup) == sha(source)))
        elif destination.exists() and sha(destination) != sha(source):
            raise ValueError(f"Existing decoded asset differs from the verified cloud copy: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)
    (workspace / "learned-new.json").replace(data / "learned-new.json")
    receipt = dict(archive_sha256=expected_hash, cloud_measurements=len(rows),
                   verified_point_files=len(files), windows_probe_binaries_saved=saved)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    ingest(parser.parse_args().data.resolve())
