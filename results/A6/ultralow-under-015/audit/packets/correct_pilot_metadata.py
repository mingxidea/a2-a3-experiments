"""Reconcile pilot metadata with independent physical packet / wire manifests."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",required=True,type=Path)
    p.add_argument("--audit",type=Path,default=Path(__file__).parent)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.pilot.resolve()==a.output.resolve():raise ValueError("Choose a separate corrected copy")
    receipt=json.loads((a.audit/"verification.json").read_bytes())
    for name in ["content_packets_96.csv","wire_stream_pairs_960.csv"]:
        if sha256((a.audit/name).read_bytes()).hexdigest()!=receipt["result_hashes"][name]:raise ValueError(name)
    packets={(r["source"],r["tag"]):r for r in read(a.audit/"content_packets_96.csv")}
    wires={(r["source"],r["tag"],r["style"]):r for r in read(a.audit/"wire_stream_pairs_960.csv")}
    rows=read(a.pilot);seen=set();n=0
    for r in rows:
        key=r["source"],r["tag"],r["style"]
        if key in seen:raise ValueError(f"Duplicate pilot row: {key}")
        seen.add(key);wire=wires[key];pack=packets[key[:2]]
        if r["content_frame_sha256"]!=pack["frame_sha256"] or r["stream_sha256"]!=wire["installed_sha256"]:raise ValueError(key)
        if float(r["first_use_bpp"])!=float(wire["first_use_bpp"]):raise ValueError(f"First use bpp mismatch: {key}")
        n+=r["offset"]!=pack["offset"]
        r["offset"]=pack["offset"]
        for dest,measured in [("first_use_bytes","first_use_bytes"),("first_use_stream","first_use_path"),("first_use_stream_sha256","first_use_sha256")]:
            if dest in r and r[dest]!=wire[measured]:raise ValueError(f"Existing pilot {dest} mismatch: {key}")
            r[dest]=wire[measured]
    with a.output.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(dict(rows=len(rows),corrected_offsets=n,pilot_sha256=sha256(a.pilot.read_bytes()).hexdigest(),copy_sha256=sha256(a.output.read_bytes()).hexdigest())))
if __name__=="__main__":main()

