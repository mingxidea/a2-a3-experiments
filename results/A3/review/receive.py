"""Check an SFTP archive against its cloud digest, extract only expected files and evaluate."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

root=Path(__file__).resolve().parent
phase=sys.argv[1]
if phase not in ("phase0","phase1","phase2","upper"):
    raise ValueError(phase)
src=root/f"{phase}-results.tar"
meta=json.loads((root/f"{phase}-ready.json").read_bytes())
with src.open("rb") as f:
    assert src.stat().st_size==meta["size"] and hashlib.file_digest(f,"sha256").hexdigest()==meta["sha256"]
with tarfile.open(src) as tf:
    for member in tf:
        path=Path(member.name)
        target=(root/path).resolve()
        if not member.isfile() or not target.is_relative_to(root) or path.parts[0] not in {
            phase,phase+".log",phase+".exit","fits" if phase=="phase1" else phase,
            {"phase2":"rd-fit","upper":"rd-upper"}.get(phase,phase)}:
            raise ValueError(member.name)
        target.parent.mkdir(parents=True,exist_ok=True)
        with tf.extractfile(member) as file:
            target.write_bytes(file.read())
assert len(list((root/phase/"out").glob("*/*.png")))==meta["outputs"]
subprocess.run([sys.executable,str(root/"evaluate.py"),phase],check=True)
