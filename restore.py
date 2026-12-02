"""Restore the release assets and verify every archived file (Python 3.11+)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    root=args.output.resolve()
    metadata=Path(__file__).resolve().parent
    seen=set()
    with (metadata/"FILES.csv").open(encoding="utf-8-sig",newline="") as f:
        inventory={r["path"]:r for r in csv.DictReader(f)}
    for item in json.loads((metadata/"assets.json").read_bytes()):
        src=args.assets/item["name"]
        assert src.stat().st_size==item["size"] and digest(src)==item["sha256"],src
        with zipfile.ZipFile(src) as archive:
            for name in archive.namelist():
                rec=inventory[name]
                target=(root/name).resolve()
                if name in seen or not target.is_relative_to(root) or rec["asset"]!=src.name:
                    raise ValueError(name)
                seen.add(name)
                if target.exists():
                    if digest(target)!=rec["sha256"]: raise FileExistsError(target)
                    continue
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp=target.with_name(target.name+".restore-part")
                with archive.open(name) as a,tmp.open("xb") as b:
                    shutil.copyfileobj(a,b,1024*1024)
                assert tmp.stat().st_size==int(rec["bytes"]) and digest(tmp)==rec["sha256"],name
                tmp.replace(target)
    assert seen==set(inventory)
    print("Verified",len(seen),"files in",root)
