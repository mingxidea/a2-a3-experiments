"""Read-only independent A6 packet verification. Outputs manifests, never changes wire assets."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

TAGS={"R_text":(145,0,None),"R005":(245,32,.005),"R0075":(368,100,.0075),"R010":(491,200,.010)}
STYLES="Vector Pop_Art LEGO Line Poly Origami Oil_Painting 3D_Chibi Rick_Morty Ghibli".split()
SOURCES=[f"kodim{i:02d}" for i in range(1,25)]
K=32768
PIXELS=393216

def digest(data):
    return hashlib.sha256(data).hexdigest()

def require(value,desc):
    if not value: raise ValueError(desc)

def tlv(data):
    parts=[]
    cursor=0
    while cursor<len(data):
        kind,n=struct.unpack_from(">BI",data,cursor)
        cursor+=5
        if n>len(data)-cursor: raise ValueError("Truncated envelope")
        parts.append((kind,data[cursor:cursor+n]))
        cursor+=n
    return parts

def save_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path("/root/a6/work"))
    p.add_argument("--codec",type=Path,default=Path("/root/a6"))
    p.add_argument("--wire",type=Path,default=Path("/root/repo/results/A2"))
    p.add_argument("--registry",type=Path,default=Path("/root/cloud-storage/A2-kodak24/received"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    sys.path[:0]=list(map(str,[a.codec,a.wire]))
    import codec_a3r4 as codec
    import wire
    codec.initialize()
    stage=a.work/"ultralow"
    plan=stage/"prepared.json"
    registry=json.loads((a.registry/"manifest.json").read_bytes())
    registry_style={r["id"]:r for r in registry["styles"]}
    registry_src={r["id"]:r for r in registry["sources"]}
    rows=json.loads(plan.read_bytes())
    roster={(r["source"],r["tag"],r["style"]):r for r in rows}
    require(len(rows)==len(roster)==960 and set(roster)==set(product(SOURCES,TAGS,STYLES)),"Source or style grid")
    a.output.mkdir(parents=True,exist_ok=True)
    banks={s:(a.registry/registry_style[s]["bank"]).read_bytes() for s in STYLES}
    for s,b in banks.items(): require(digest(b)==registry_style[s]["bank_sha256"],"Registry bank hash "+s)
    frames=[];streams=[];offset_map=[]
    for src,tag in product(SOURCES,TAGS):
        key=f"{src}-{tag}"
        cap,minimum,target=TAGS[tag]
        fit=a.work/"fit"/key
        frame=(fit/"content.bin").read_bytes()
        reference=np.load(fit/"reference.npy",allow_pickle=False)
        training=json.loads((fit/"training.json").read_bytes())
        magic,prof,w,h,scale,offset,flags,caption_length=struct.unpack_from("<4sBHHdbbB",frame)
        expected_crc=struct.unpack_from("<I",frame,len(frame)-4)[0]
        check=lambda flag,name:require(flag,f"{key}: {name}")
        check(magic==b"A3R4" and prof==1 and w*h==PIXELS and {w,h}=={512,768} and flags in (0,1),"header")
        check(expected_crc==zlib.crc32(frame[:-4])&0xffffffff,"CRC")
        start=20+caption_length
        rawcap=frame[20:start]
        caption=(zlib.decompress(rawcap,-15) if flags else rawcap).decode("utf-8")
        srcmeta=registry_src[src]
        check(srcmeta["width"]==w and srcmeta["height"]==h and srcmeta["caption"]==caption,"A2 source binding")
        if tag=="R_text":
            check(scale==0 and offset==0 and len(frame)==start+4 and training["steps"]==0,"text-only packet")
            codes=np.zeros(K,dtype=np.int64); cdfbytes=payloadbytes=0
        else:
            check(-127<=offset<0 and math.isfinite(scale) and scale>0,"quantizer")
            cdfbytes=2*(-2*offset+1)
            table=[0,*np.frombuffer(frame[start:start+cdfbytes],dtype="<u2").tolist(),65536]
            check(all(l<r for l,r in zip(table,table[1:])),"CDF monotonicity")
            payload=frame[start+cdfbytes:-4];payloadbytes=len(payload)
            check(payloadbytes>0,"empty payload")
            indexes=[0]*K
            symbols=codec.ANS.RansDecoder().decode_with_indexes(payload,indexes,[table],[len(table)],[offset])
            codes=np.asarray(symbols,dtype=np.int64)
            check(len(codes)==K and codes.min()>=offset and codes.max()<=-offset,"symbol range")
            check(codec.ANS.RansEncoder().encode_with_indexes(symbols,indexes,[table],[len(table)],[offset])==payload,"rANS re-encode")
        nonzero=int(np.count_nonzero(codes))
        vector=(codes.astype(np.float64)*scale).astype("<f4")
        check(reference.shape==(K,) and reference.dtype==np.dtype("<f4") and vector.tobytes()==reference.tobytes(),"reference bytes")
        official_meta,official=codec.decode(frame)
        check(np.array_equal(codes,codec.decode_codes(frame)) and official.tobytes()==vector.tobytes(),"A3R4 decoder")
        check((official_meta["offset"],official_meta["scale"],official_meta["caption"])==(offset,scale,caption),"decoder metadata")
        check(nonzero>=minimum and len(frame)+11<=cap and training["k"]==K,"budget or sparsity")
        if tag!="R_text":
            wins=[c for c in training["candidates"] if c["step"]==training["selected_step"]]
            check(len(wins)==1 and wins[0]["nonzero_coefficients"]==nonzero and wins[0]["scale"]==scale,"training selection")
        fsha=digest(frame); vsha=digest(vector.tobytes())
        frames.append(dict(source=src,tag=tag,width=w,height=h,frame_bytes=len(frame),header_bytes=20,caption_bytes=caption_length,
                           cdf_bytes=cdfbytes,rans_bytes=payloadbytes,crc32_le=f"{expected_crc:08x}",offset=offset,scale=scale,
                           k=K,nonzero=nonzero,min_nonzero=minimum,installed_cap_bytes=cap,installed_bytes=len(frame)+11,
                           frame_sha256=fsha,reference_vector_sha256=vsha,reference_npy_sha256=digest((fit/"reference.npy").read_bytes()),
                           codes_int32le_sha256=digest(codes.astype("<i4").tobytes()),max_abs_error=0,passed=True))
        for style in STYLES:
            r=roster[(src,tag,style)]
            check((r["key"],r["k"],r["width"],r["height"],r["source_pixels"],r["caption"])==(key,K,w,h,PIXELS,caption),"prepared identity")
            check((r["budget_cap_bytes"],r["target_bpp"],r["min_nonzero"],r["nonzero_coefficients"],r["scale"])==(cap,target,minimum,nonzero,scale),"prepared quantizer or cap")
            check(r["content_frame_sha256"]==fsha and r["content_frame_bytes"]==len(frame) and r["theta_sha256"]==vsha,"prepared bytes or vector")
            check(r["style_sha256"]==digest(banks[style]),"prepared style registry")
            request=bytes([wire.STYLES.index(style)])
            installedpath=stage/"streams"/key/(style+".installed.bin")
            coldpath=installedpath.with_name(style+".first-use.bin")
            check(installedpath==a.work/r["stream"] and coldpath==a.work/r["first_use_stream"],"stream path")
            installed=installedpath.read_bytes();cold=coldpath.read_bytes()
            check(tlv(installed)==[(1,frame),(3,request)],"installed TLV or style")
            check(tlv(cold)==[(1,frame),(2,banks[style]),(3,request)],"cold TLV or bank")
            check(len(installed)==len(frame)+11 and len(cold)==len(installed)+len(banks[style])+5,"envelope sizes")
            check(digest(installed)==r["stream_sha256"] and digest(cold)==r["first_use_stream_sha256"],"stream SHA")
            check(r["installed_bytes"]==len(installed) and r["first_use_bytes"]==len(cold),"manifest sizes")
            check(8*len(installed)/PIXELS==r["installed_bpp"]==r["bpp"] and 8*len(cold)/PIXELS==r["first_use_bpp"],"manifest bpp")
            if r["offset"]!=offset:
                offset_map.append(dict(source=src,tag=tag,style=style,key=key,prepared_offset=r["offset"],wire_offset=offset,frame_sha256=fsha))
            streams.append(dict(source=src,tag=tag,style=style,key=key,style_index=request[0],content_frame_sha256=fsha,
                                installed_path=r["stream"],installed_bytes=len(installed),installed_bpp=r["installed_bpp"],installed_sha256=digest(installed),
                                first_use_path=r["first_use_stream"],first_use_bytes=len(cold),first_use_bpp=r["first_use_bpp"],first_use_sha256=digest(cold),
                                style_payload_bytes=len(banks[style]),style_bank_sha256=digest(banks[style]),passed=True))
    check_files={str((stage/"streams"/r["key"]/(r["style"]+ext)).relative_to(stage/"streams")) for r in streams for ext in (".installed.bin",".first-use.bin")}
    actual_files={str(p.relative_to(stage/"streams")) for p in (stage/"streams").rglob("*.bin")}
    require(check_files==actual_files,"unaccounted stream files")
    save_csv(a.output/"content_packets_96.csv",frames)
    save_csv(a.output/"wire_stream_pairs_960.csv",streams)
    if offset_map:save_csv(a.output/"prepared_offset_corrections.csv",offset_map)
    stats={}
    for tag in TAGS:
        rows=[r for r in streams if r["tag"]==tag]; f=[r for r in frames if r["tag"]==tag]
        stats[tag]={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in ["installed_bytes","first_use_bytes","installed_bpp","first_use_bpp"]}
        stats[tag]["nonzero"]=[min(r["nonzero"] for r in f),max(r["nonzero"] for r in f)]
    receipt=dict(content_packets=len(frames),installed_streams=len(streams),first_use_streams=len(streams),physical_stream_files=len(actual_files),
                 crc_pass=len(frames),bit_exact_reference_vectors=len(frames),nontext_rans_byte_identical=72,
                 prepared_offset_mismatches=len(offset_map),mismatches_by_tag=dict(Counter(r["tag"] for r in offset_map)),
                 prepared_sha256=digest(plan.read_bytes()),codec_sha256=digest(Path(codec.__file__).read_bytes()),
                 wire_schema_sha256=digest(Path(wire.__file__).read_bytes()),registry_sha256=digest((a.registry/"manifest.json").read_bytes()),
                 verifier_sha256=digest(Path(__file__).read_bytes()),per_tag=stats,
                 result_hashes={n.name:digest(n.read_bytes()) for n in a.output.glob("*.csv")})
    (a.output/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(json.dumps(receipt,indent=2))
if __name__=="__main__":main()

