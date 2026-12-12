"""Offline verification from a clean temporary copy. Run from any working directory."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def validate(base):
    items = {}
    for row in (base / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, path = row.split("  ", 1)
        rel = Path(path)
        if rel.is_absolute() or ".." in rel.parts or rel in items:
            raise ValueError(f"Invalid path {path}")
        src = base / rel
        if src.is_symlink() or not src.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"Non-local file {path}")
        if sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch {path}")
        items[rel] = expected
    return items


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    files = validate(ROOT)
    print(f"Validated {len(files)} published files.", flush=True)
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        for rel in [*files, Path("SHA256SUMS")]:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, tmp / rel)
        scripts = [
            ["six/analyze.py"], ["development/analyze.py"], ["controls/check.py"],
            ["rankings/build.py"], ["viewer/verify.py"], ["research/sensitivity.py"],
            ["research/competition.py"], ["research/factorial/build.py", "--check"],
            ["research/anchors/audit.py", "--self-test"],
        ]
        for entry in scripts:
            print("\n"+" ".join(entry), flush=True)
            subprocess.run([sys.executable, "-B", str(tmp / entry[0]), *entry[1:]], cwd=tmp, check=True)
        if validate(tmp) != files:
            raise ValueError("Manifest changed")
        print("\n复核完成。五档停止和起始系数筛查未通过均为预期的实验结果。")


if __name__ == "__main__":
    main()
