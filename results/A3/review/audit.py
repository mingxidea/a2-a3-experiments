"""Independent audit of archived Phase 0 packets and fresh NR scores."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

A3 = Path(__file__).resolve().parent.parent
ROOT = A3.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"results/A2"),str(A3/"strong-nine")]
import wire
from style_condition.phase2_packet import read_packet

def rows():
    with (A3/"review/initial-30.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def audit():
    records = []
    for r in rows():
        b = int(r["bits"])
        if b == 8:
            continue
        p=ROOT/r["stream"]
        (k,body),(s,request)=wire.unpack(p)
        assert (k,s)==(1,3) and len(request)==1 and wire.STYLES[request[0]]==r["style"]
        assert hashlib.sha256(body[:-32]).digest()==body[-32:] and body[:4]==b"A3Z1"
        n=struct.unpack_from("<H",body,4)[0]
        header=json.loads(body[6:6+n])
        q=np.frombuffer(zlib.decompress(body[6+n:-32]),dtype="i1")
        original,vec,_=read_packet(ROOT/f"experiments/kodak_style_routes/full24/input/content/{r['source']}.vup")
        assert header["caption"]==original["caption"] and q.size==header["size"]==32768
        maximum=2**(b-1)-1
        scale=float(np.max(np.abs(vec)))/maximum
        assert header["scale"]==scale
        expected=(np.rint(vec.astype("float64")/scale).clip(-maximum,maximum)*scale).astype("<f4")
        decoded=(q.astype("float64")*header["scale"]).astype("<f4")
        err=float(np.abs(expected-decoded).max())
        assert err==0 and hashlib.sha256(p.read_bytes()).hexdigest()==r["stream_sha256"]
        payload=len(body)-6-n-32
        size=p.stat().st_size
        assert size==int(r["installed_bytes"])==5+6+n+payload+32+6
        assert size*8/(header["source_width"]*header["source_height"])==float(r["bpp"])
        records.append(f"{r['source']} {r['style']} Q{b} json={n} deflate_with_wrapper={payload} installed_bytes={size} max_abs_error={err}")
    assert len(records)==20
    return records

def rescore(metric):
    from score import build
    calc=build(metric)
    diffs=[]
    for r in rows():
        path=ROOT/r["image"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
        value=calc(path,None,r["style"])[metric]
        assert math.isfinite(value)
        diffs.append(abs(value-float(r[metric])))
    assert max(diffs)<.005
    print(json.dumps(dict(metric=metric,pid=os.getpid(),process_start_replay=True,
                          finite_scores=len(diffs),max_abs_delta_vs_archived=max(diffs))),flush=True)

if __name__=="__main__":
    if len(sys.argv)>1:
        rescore(sys.argv[1])
    else:
        lines=audit()
        for m in ("liqe","qualiclip","qrealign"):
            lines.append((A3/f"review/{m}-pid.log").read_bytes().splitlines()[-1].decode("ascii"))
        assert len({json.loads(row)["pid"] for row in lines[-3:]})==3
        (A3/"verification.log").write_text("\n".join(lines)+"\n",encoding="utf8")
