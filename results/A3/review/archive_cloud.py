"""Publish finished experiment assets to SFTP after the phase exits successfully."""
from pathlib import Path
import hashlib
import json
import tarfile
import time
import sys

root=Path(__file__).resolve().parent
for phase in (sys.argv[1:] or ("phase0","phase1","phase2")):
    while not (root/f"{phase}.exit").exists():
        for dependency in (["fit"] if phase=="phase1" else ["fit","rd"] if phase=="phase2" else []):
            flag=root/f"{dependency}.exit"
            if flag.exists() and flag.read_text().strip() not in ("","0"):
                raise RuntimeError(dependency)
        time.sleep(5)
    assert (root/f"{phase}.exit").read_text().strip()=="0"
    phase_root=root/phase
    rows=json.loads((phase_root/"rows.json").read_bytes())
    assert len(list((phase_root/"out").glob("*/*.png")))==len(rows)
    files=[phase_root/"rows.json",root/f"{phase}.exit",root/f"{phase}.log"]
    for d in (phase_root/"out",phase_root/"streams"):
        files.extend(p for p in d.rglob("*") if p.is_file())
    if phase=="phase1":
        files.extend(p for p in (root/"fits").rglob("*") if p.is_file())
    if phase=="phase2":
        files.extend(p for p in (root/"rd-fit").rglob("*") if p.is_file())
    if phase=="upper":
        files.extend(p for p in (root/"rd-upper").rglob("*") if p.is_file())
    target=root/f"{phase}-results.tar"
    partial=target.with_suffix(".partial")
    with tarfile.open(partial,"w") as bundle:
        for p in files:
            bundle.add(p,arcname=p.relative_to(root))
    partial.replace(target)
    record=dict(size=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),outputs=len(rows))
    (root/f"{phase}-ready.json").write_text(json.dumps(record))
