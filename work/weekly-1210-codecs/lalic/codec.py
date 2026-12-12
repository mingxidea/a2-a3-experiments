"""Run the frozen official LALIC weights with a CPU BiWKV4 forward translation."""
import argparse
import csv
import ctypes
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import struct
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[2]
RESULTS=ROOT/"results/weekly-1210-codecs/lalic"
UPSTREAM=WORK/"src/RwkvCompress-d2808464be304a956ff94687b1b0f2c1e68fe8dc"
REFERENCES=ROOT/"experiments/kodak_style_routes/full24/input/sources"
HEADER=struct.Struct("<4sBIIIIHHHH")
SLICE=struct.Struct("<HHH")
UINT32=struct.Struct("<I")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def cpu_operator():
    native=ctypes.CDLL(str(WORK/"biwkv_cpu.dll"))
    apply=native.biwkv_cpu
    apply.restype=None
    apply.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*5
    def run(w,u,k,v):
        if k.ndim!=3 or k.shape!=v.shape or not (w.numel()==u.numel()==k.shape[-1]):
            raise ValueError("Invalid BiWKV dimensions")
        values=[x.detach().cpu().float().contiguous() for x in (w,u,k,v)]
        out=torch.empty_like(values[2])
        apply(*k.shape,*(x.data_ptr() for x in [*values,out]))
        return out.to(w.dtype)
    return run


def verify_operator(run):
    rng=np.random.default_rng(1209)
    maximum=0.
    for b,t,c in ((1,1,16),(1,32,16),(2,33,16),(1,108,32)):
        w=rng.uniform(-.03,.05,size=c).astype("float32")
        u=rng.uniform(-1,1,size=c).astype("float32")
        k=rng.normal(size=(b,t,c)).astype("float32")
        v=rng.normal(size=(b,t,c)).astype("float32")
        actual=run(*map(torch.from_numpy,(w,u,k,v))).numpy()
        # Dense chunk-aware equation reproduces the published CUDA's
        # one-step shift for past tokens already visited inside this chunk.
        chunk=(t+31)//32
        expected=np.empty_like(actual,dtype=float)
        for i in range(t):
            positions=np.arange(t)
            distance=np.abs(positions-i)-( (positions<i) & (positions//chunk==i//chunk) )
            log=k.astype(float)-distance[None,:,None]*w[None,None,:]
            log[:,i,:]=k[:,i,:]+u
            shift=np.max(log,axis=1,keepdims=True)
            p=np.exp(log-shift)
            visited=(positions>=i//chunk*chunk)&(positions>i//chunk*chunk)&(positions<=i)
            p[:,visited,:]+=(1-np.exp(w))*np.exp(k[:,visited,:]+(i-positions[visited])[None,:,None]*w-shift)
            expected[:,i,:]=(p*v).sum(axis=1)/(p.sum(axis=1)+1.e-6)
        maximum=max(maximum,float(np.max(np.abs(actual-expected))))
    assert maximum<8.e-6, maximum
    return maximum


def load_model(checkpoint, apply):
    sys.path.insert(0,str(UPSTREAM))
    import models.lalic as upstream
    upstream.load_biwkv4=lambda: None
    upstream.RUN_BiWKV4=apply
    checkpoint=torch.load(checkpoint,map_location="cpu",weights_only=True)
    weights=checkpoint.get("state_dict",checkpoint.get("model_state_dict",checkpoint))
    keys={}
    for k,v in weights.items():
        if k.startswith("module."): k=k.removeprefix("module.")
        if ".downsample." in k: k=k.replace("downsample","skip")
        if "entropy_bottleneck" in k:
            for key,dest in (("matrices.","_matrix"),("biases.","_bias"),("factors.","_factor")):
                k=k.replace("entropy_bottleneck."+key,"entropy_bottleneck."+dest)
        keys[k]=v
    model=upstream.LALIC.from_state_dict(keys,strict=True).eval()
    model.update()
    return model


def pad(x,w,h):
    pw,ph=(-w)%128,(-h)%128
    margins=(pw//2,pw-pw//2,ph//2,ph-ph//2)
    return F.pad(x,margins),margins


def container(q,w,h,internal_w,internal_h,compressed):
    streams=[]
    for chunk in compressed["strings"]:
        if len(chunk)!=1 or not isinstance(chunk[0],bytes):
            raise ValueError("Expected a single byte stream per component")
        streams.append(chunk[0])
    shapes=compressed["shape"]
    z_h,z_w=shapes["hyper"]
    slices=shapes["y"]
    return (HEADER.pack(b"LLC1",q,w,h,internal_w,internal_h,z_h,z_w,len(streams),len(slices))+
            b"".join(SLICE.pack(*shape) for shape in slices)+
            b"".join(UINT32.pack(len(s)) for s in streams)+b"".join(streams))


def unpack(binary):
    magic,quality,w,h,internal_w,internal_h,z_h,z_w,n,n_slices=HEADER.unpack_from(binary)
    if magic!=b"LLC1" or n<1 or n>32 or not (w and h and internal_w and internal_h and z_h and z_w and n_slices==5):
        raise ValueError("Invalid LALIC envelope")
    slices=[SLICE.unpack_from(binary, HEADER.size+i*SLICE.size) for i in range(n_slices)]
    start=HEADER.size+n_slices*SLICE.size
    lengths=struct.unpack_from(f"<{n}I",binary,start)
    cursor=start+n*UINT32.size
    if sum(lengths)+cursor!=len(binary):
        raise ValueError("Inconsistent stream lengths")
    streams=[]
    for length in lengths:
        streams.append([binary[cursor:cursor+length]])
        cursor+=length
    return quality,w,h,internal_w,internal_h,{"hyper":(z_h,z_w),"y":slices},streams,lengths


def write(path,rows):
    tmp=path.with_suffix(".part")
    with tmp.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def rel(path):
    return path.resolve().relative_to(ROOT).as_posix()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality",type=int,choices=[1,2],default=1)
    parser.add_argument("--limit",type=int,default=24)
    parser.add_argument("--internal-long-edge",type=int,default=0,help="0 keeps source resolution; positive fixes an external bicubic long-edge limit")
    parser.add_argument("--threads",type=int,default=3)
    a=parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    apply=cpu_operator()
    error=verify_operator(apply)
    print(f"CPU BiWKV dense-check max error {error:.2g}",flush=True)
    checkpoint=WORK/f"lalic-q{a.quality}.pth"
    model_sha=sha(checkpoint)
    checksums={1:"7ee052024ae70dec61f14f1b480706797e7855952818170aa560e20536f20584",
               2:"371c4467ef4e26e9c0f9ea9c298653cf9322c49dffc0be7fccbe708d0eff4f7a"}
    assert model_sha==checksums[a.quality]
    model=load_model(checkpoint,apply)
    sources=sorted(REFERENCES.glob("kodim*.png"))
    assert len(sources)==24
    scale=a.internal_long_edge
    setting=f"q{a.quality}-bicubic-{scale}" if scale else f"q{a.quality}-native"
    save_root=WORK/f"kodak-{setting}"
    save_root.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True,exist_ok=True)
    table=RESULTS/("per-image.csv" if a.quality==1 and not scale else f"per-image-{setting}.csv")
    rows=[]
    if table.is_file():
        with table.open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        for row,source in zip(rows,sources,strict=False):
            assert row["source"]==source.stem and row["checkpoint_sha256"]==model_sha
            for path_col,digest_col in (("reference","reference_sha256"),("image","image_sha256"),("stream","stream_sha256")):
                assert sha(ROOT/row[path_col])==row[digest_col]
    with torch.inference_mode():
        for source in sources[len(rows):a.limit]:
            with Image.open(source) as picture:
                w,h=picture.size
                original=np.array(picture.convert("RGB"),dtype=np.uint8)
            x=torch.from_numpy(original).permute(2,0,1)[None].float()/255
            iw,ih=(max(1,round(w*scale/max(w,h))),max(1,round(h*scale/max(w,h)))) if scale else (w,h)
            internal = np.array(Image.fromarray(original).resize((iw,ih),Image.Resampling.BICUBIC)) if scale else original
            xx_input=torch.from_numpy(internal).permute(2,0,1)[None].float()/255
            x_pad,margins=pad(xx_input,iw,ih)
            begin=time.perf_counter()
            compressed=model.compress(x_pad)
            packed=container(a.quality,w,h,iw,ih,compressed)
            stream=save_root/(source.stem+".llc")
            stream.write_bytes(packed)
            enc=time.perf_counter()-begin
            parsed_q,d_w,d_h,d_iw,d_ih,zshape,decoded_components,lengths=unpack(stream.read_bytes())
            assert (parsed_q,d_w,d_h,d_iw,d_ih,zshape)==(a.quality,w,h,iw,ih,compressed["shape"])
            assert decoded_components==compressed["strings"]
            del compressed,packed
            begin=time.perf_counter()
            decoded=model.decompress(decoded_components,zshape)["x_hat"].clamp(0,1)
            xx,_,yy,_=margins
            decoded=decoded[...,yy:yy+d_ih,xx:xx+d_iw]
            if scale:
                png8=np.round(decoded[0].permute(1,2,0).numpy()*255).astype("uint8")
                restored=np.array(Image.fromarray(png8).resize((d_w,d_h),Image.Resampling.BICUBIC))
                decoded=torch.from_numpy(restored).permute(2,0,1)[None].float()/255
            dec=time.perf_counter()-begin
            assert torch.isfinite(decoded).all() and tuple(decoded.shape)==tuple(x.shape)
            rgb=np.round(decoded[0].permute(1,2,0).numpy()*255).astype("uint8")
            output=save_root/source.name
            Image.fromarray(rgb).save(output)
            nbytes=stream.stat().st_size
            psnr_float=-10*math.log10(torch.mean((decoded-x).square()).item())
            psnr_rgb8=10*math.log10(255**2/np.mean((original.astype(float)-rgb.astype(float))**2))
            row=dict(source=source.stem,codec="LALIC",setting=setting,width=w,height=h,internal_width=iw,internal_height=ih,
                     stream_bytes=nbytes,bpp=nbytes*8/(w*h),stream_sha256=sha(stream),
                     image=rel(output),reference=rel(source),stream=rel(stream),
                     image_sha256=sha(output),reference_sha256=sha(source),
                     payload_bytes=sum(lengths),container_overhead=nbytes-sum(lengths),
                     bpp_payload=sum(lengths)*8/(w*h),psnr_db=psnr_rgb8,psnr_float=psnr_float,
                     enc_seconds=enc,dec_seconds=dec,checkpoint_sha256=model_sha)
            rows.append(row)
            write(table,rows)
            print(f"{source.stem} {nbytes} bytes {row['bpp']:.6f} bpp {psnr_float:.4f} dB {enc:.2f}s/{dec:.2f}s",flush=True)
    receipt=dict(images=len(rows),source_pixels=sum(int(r["width"])*int(r["height"]) for r in rows),
                 stream_bytes=sum(int(r["stream_bytes"]) for r in rows),
                 macro_bpp=fmean(float(r["bpp"]) for r in rows),
                 macro_payload_bpp=fmean(float(r["bpp_payload"]) for r in rows),
                 macro_psnr_float=fmean(float(r["psnr_float"]) for r in rows),
                 macro_psnr_rgb8=fmean(float(r["psnr_db"]) for r in rows),
                 source_commit="d2808464be304a956ff94687b1b0f2c1e68fe8dc",
                 checkpoint_sha256=model_sha,biwkv_cpu_source_sha256=sha(WORK/"biwkv_cpu.cpp"),
                 table_sha256=sha(table),dense_fp32_max_error=error,torch=str(torch.__version__),
                 timing_threads=a.threads)
    (RESULTS/f"{setting}-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()




