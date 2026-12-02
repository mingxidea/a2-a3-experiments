"""Encode measured A3 packets, independently decode them, then render using frozen A2."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import zlib
import numpy as np

WORK=Path(__file__).resolve().parent
CLOUD=Path("/root/cloud-storage")
A2=CLOUD/"A2-kodak24"
RX=A2/"received"
sys.path.insert(0,str(A2))
import wire
from style_condition import phase2_packet as packet

SOURCES=("kodim03","kodim13","kodim23")
STYLES=("Pixel","3D_Chibi","Pop_Art","Paper_Cutting")
OLD={"kodim18":["Pop_Art","Pixel","3D_Chibi"],"kodim03":["Pop_Art","3D_Chibi","Ghibli"],
     "kodim24":["3D_Chibi","Vector","Pop_Art"],"kodim23":["Pixel"]}

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def wrap(meta,codes,scale,bits):
    header=packet.canonical_json(dict(meta,bits=bits,scale=float(scale),size=len(codes)))
    body=b"A3Z1"+struct.pack("<H",len(header))+header+zlib.compress(codes.tobytes(),9)
    return body+hashlib.sha256(body).digest()

def ptq(meta,vec,bits,target=False):
    limit=2**(bits-1)-1
    best=None
    for factor in (np.linspace(.48,1.,27) if target else [1.]):
        scale=float(np.max(np.abs(vec)))*float(factor)/limit or 1.
        codes=np.rint(vec.astype("float64")/scale).clip(-limit,limit).astype("i1")
        body=wrap(meta,codes,scale,bits)
        bpp=(len(body)+11)*8/(meta["source_width"]*meta["source_height"])
        err=abs(bpp-.075)
        if best is None or err<best[0]:
            best=(err,body,(codes.astype("float64")*scale).astype("<f4"))
    return best[1:]

def unpack(body):
    assert hashlib.sha256(body[:-32]).digest()==body[-32:]
    end=6+struct.unpack_from("<H",body,4)[0]
    header=json.loads(body[6:end])
    if body[:4]==b"A3Z1":
        codes=np.frombuffer(zlib.decompress(body[end:-32]),dtype="i1")
    elif body[:4]==b"A3R1":
        from rd import decode_symbols
        codes=decode_symbols(header,body[end:-32])
    else:
        raise ValueError("Unknown format")
    assert len(codes)==header["size"]
    return header,(codes.astype("float64")*header["scale"]).astype("<f4")

def prepare(phase,tag,src,styles,body,expected):
    registry=json.loads((RX/"manifest.json").read_bytes())
    base=WORK/phase
    key=f"{src}-{tag}"
    rows=[]
    for style in styles:
        request=wire.frame(3,bytes([wire.STYLES.index(style)]))
        stream=base/"streams"/key/(style+".installed.bin")
        stream.parent.mkdir(parents=True,exist_ok=True)
        stream.write_bytes(wire.frame(1,body)+request)
        (ct,content),(st,ref)=wire.unpack(stream)
        assert (ct,st)==(1,3) and wire.STYLES[ref[0]]==style
        h,v=unpack(content)
        err=float(np.max(np.abs(expected-v)))
        assert err==0
        k=h["size"]; w=h["source_width"]; height=h["source_height"]
        folder=base/f"receiver-{k}-{w}x{height}"
        adapter=folder/f"content/{key}.vup"
        adapter.parent.mkdir(parents=True,exist_ok=True)
        if not adapter.exists():
            settings={x:h[x] for x in packet.FIELDS if x not in ("scale","size","bits")}
            packet.write_packet(adapter,v,bits=32,**settings)
        assert np.array_equal(packet.read_packet(adapter)[1],v)
        adapter.with_suffix(".json").write_text(json.dumps(dict(source_id=key,style_id="No_Style",packet_sha256=sha(adapter.read_bytes()))))
        bank=next(r for r in registry["styles"] if r["id"]==style)
        bankpath=RX/bank["bank"]
        bankbytes=bankpath.read_bytes()
        assert sha(bankbytes)==bank["bank_sha256"]
        cold=stream.with_name(style+".first-use.bin")
        cold.write_bytes(wire.frame(1,body)+wire.frame(2,bankbytes)+request)
        assert list(wire.unpack(cold))==[(1,body),(2,bankbytes),(3,ref)]
        size=stream.stat().st_size
        rows.append(dict(source=src,style=style,tag=tag,key=key,k=k,width=w,height=height,
            stream=str(stream.relative_to(WORK)),stream_sha256=sha(stream.read_bytes()),
            installed_bytes=size,bpp=size*8/(w*height),first_use_bpp=cold.stat().st_size*8/(w*height),
            max_abs_error=err,theta_sha256=sha(v.tobytes()),scale=h["scale"],caption=h["caption"]))
    return rows

def make(phase):
    result=[]
    for src in sorted(set(OLD)|set(SOURCES) if phase=="phase0" else SOURCES):
        meta,vec,info=packet.read_packet(RX/f"content/{src}.vup")
        assert info["sha256"]==json.loads((RX/f"content/{src}.json").read_bytes())["packet_sha256"]
        styles=sorted(set(OLD.get(src,[]))|set(STYLES if src in SOURCES else []))
        if phase=="phase0":
            for tag,bits,target in (("Q2",2,False),("T075",2,True),("Q3",3,False),("Q4",4,False)):
                subset=styles if bits==2 else [s for s in styles if s not in OLD.get(src,[])]
                if subset:
                    result.extend(prepare(phase,tag,src,subset,*ptq(meta,vec,bits,target)))
        elif phase=="phase1":
            for k in (8192,4096):
                vec=np.load(WORK/f"fits/{src}-{k}.npy")
                for b in (4,3):
                    result.extend(prepare(phase,f"K{k}-Q{b}",src,STYLES,*ptq(meta,vec,b)))
        else:
            from rd import rd_points
            for tag,body,expected in rd_points(src,meta,phase=="upper"):
                result.extend(prepare(phase,tag,src,STYLES,body,expected))
    (WORK/phase/"rows.json").write_text(json.dumps(result,indent=1))

def render(phase,rows):
    import receiver
    original=receiver.generate
    allowed=defaultdict(set)
    for r in rows:
        allowed[r["key"]].add(r["style"])
    def selected(args,content,bank,*rest):
        for key,val in content.items():
            original(args,{key:val},{s:bank[s] for s in sorted(allowed[key])},*rest)
    receiver.generate=selected
    groups=defaultdict(list)
    for r in rows:
        groups[r["k"],r["width"],r["height"]].append(r)
    for (k,w,h),group in groups.items():
        folder=WORK/phase/f"receiver-{k}-{w}x{h}"
        sources={r["key"]:dict(id=r["key"],width=w,height=h,caption=r["caption"]) for r in group}
        bank=json.loads((RX/"manifest.json").read_bytes())["styles"]
        bank=[r for r in bank if any(r["id"]==p["style"] for p in group)]
        (folder/"bank").mkdir(exist_ok=True)
        for r in bank:
            (folder/r["bank"]).write_bytes((RX/r["bank"]).read_bytes())
        (folder/"manifest.json").write_text(json.dumps(dict(sources=list(sources.values()),styles=bank)))
        (folder/"style_prompts.json").write_bytes((RX/"style_prompts.json").read_bytes())
        sys.argv=["receiver.py","--input",str(folder),"--out",str(WORK/phase/"out"),
            "--width",str(w),"--height",str(h),"--native-cfg","--cfg","4","--steps","30",
            "--content-gain","1","--style-gain","1","--style-text","--controls","none","--seed","42","--resume"]
        receiver.main()
        receiver.native.codec.clear_memory()

if __name__=="__main__":
    phase=sys.argv[1]
    if phase=="upper":
        import subprocess
        subprocess.run([sys.executable,"-u",str(WORK/"rd.py"),"refine"],check=True)
    make(phase)
    render(phase,json.loads((WORK/phase/"rows.json").read_bytes()))
