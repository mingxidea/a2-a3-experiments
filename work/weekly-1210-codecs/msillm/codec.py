"""Kodak real-byte wrapper around the pinned official MS-ILLM codec."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import zlib


HOME_DIR = Path(__file__).resolve().parent
REPO = HOME_DIR.parents[2]
REV = "3f122808255a2278eea049119367eb3abc434862"
UPSTREAM = HOME_DIR / f"NeuralCompression-{REV}"
DEP = Path("M:/风格建模备份-20261119-1639/work/a2-codec-deps/compressai-1.2.8")
SOURCES = REPO / "experiments/kodak_style_routes/full24/input/sources"
OUTPUT = REPO / "results/weekly-1210-codecs/msillm"
SETTINGS = {"vlo1": (1,"0.00218"), "vlo2": (2,"0.00438"), "q1": (3,"0.035")}
HEADER = struct.Struct(">4sBHHHHII")
CRC = struct.Struct(">I")
MAGIC = b"MSI1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pack(quality, data):
    a, b = data.latent_strings[0], data.hyper_latent_strings[0]
    body = HEADER.pack(MAGIC,quality,*data.image_size,*data.padded_size,len(a),len(b)) + a + b
    return body + CRC.pack(zlib.crc32(body))


def unpack(quality, blob, output_type):
    magic, kind, h,w,hp,wp,n,m = HEADER.unpack_from(blob)
    size = HEADER.size
    if (magic != MAGIC or kind != quality or len(blob)!=size+n+m+CRC.size or min(n,m,h,w)<=0
            or hp!=(h+63)//64*64 or wp!=(w+63)//64*64
            or zlib.crc32(blob[:-CRC.size]) != CRC.unpack_from(blob,len(blob)-CRC.size)[0]):
        raise ValueError("Invalid MS-ILLM file header, lengths, or CRC")
    return output_type(latent_strings=[blob[size:size+n]], hyper_latent_strings=[blob[size+n:size+n+m]], image_size=(h,w), padded_size=(hp,wp))


def runtime(setting, threads):
    paths = [UPSTREAM, HOME_DIR/"deps", DEP, REPO/"work/kodak-nr/liqe/vendor", REPO/"work/topiq/vendor"]
    sys.path[:0]=[str(p) for p in paths]
    import torch
    from neuralcompression.models import HiFiCAutoencoder
    from neuralcompression import HyperpriorCompressedOutput

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    _, target = SETTINGS[setting]
    checkpoint = HOME_DIR / f"msillm_target_{target}bpp.ckpt"
    start = time.perf_counter()
    model = HiFiCAutoencoder().eval()
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    del state
    model.update()
    receipt = dict(official_commit=REV,weights_sha256=digest(checkpoint),weights_bytes=checkpoint.stat().st_size,
                   torch=torch.__version__,cpu_threads=threads,device="cpu",model_load_s=time.perf_counter()-start,
                   checkpoint=str(checkpoint),ans_sha256=digest(next((DEP/"compressai").glob("ans*.pyd"))))
    return model, HyperpriorCompressedOutput, receipt


def main():
    import os

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("encode","decode"))
    parser.add_argument("setting",choices=SETTINGS)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--limit",type=int,default=24)
    args=parser.parse_args()
    if not 1<=args.limit<=24 or args.threads<1:
        parser.error("Expected one to 24 Kodak images and at least one CPU thread")
    model, output_type, receipt = runtime(args.setting,args.threads)
    import torch
    import numpy as np
    from PIL import Image

    root=OUTPUT/args.setting
    streams,images=root/"streams",root/"images"
    for directory in (streams,images):
        directory.mkdir(parents=True,exist_ok=True)
    quality,target=SETTINGS[args.setting]
    rows=[]
    with torch.inference_mode():
        for i in range(1,args.limit+1):
            source=f"kodim{i:02}"
            path=streams/(source+".msi")
            start=time.perf_counter()
            if args.mode=="encode":
                file=SOURCES/(source+".png")
                with Image.open(file) as im:
                    data=np.asarray(im.convert("RGB"),dtype=np.uint8).copy()
                inp=torch.from_numpy(data).permute(2,0,1).unsqueeze(0).float()/255
                start=time.perf_counter()
                encoded=model.compress(inp)
                path.write_bytes(pack(quality,encoded))
                row=dict(reference=str(file),reference_sha256=digest(file))
            else:
                encoded=unpack(quality,path.read_bytes(),output_type)
                recon=model.decompress(encoded)
                data=recon.squeeze(0).permute(1,2,0).mul(255).round().to(torch.uint8).numpy()
                file=images/(source+".png")
                Image.fromarray(data).save(file)
                row=dict(image=str(file),image_sha256=digest(file))
            height,width=encoded.image_size
            n=len(encoded.latent_strings[0]); m=len(encoded.hyper_latent_strings[0])
            size=path.stat().st_size
            if size!=n+m+HEADER.size+CRC.size:
                raise ValueError("Unexpected disk length")
            rows.append(dict(codec="MS-ILLM",setting=args.setting,source=source,
                             nominal_bpp=target,width=width,height=height,stream_bytes=size,
                             latent_bytes=n,hyper_bytes=m,container_bytes=HEADER.size+CRC.size,
                             bpp=size*8/(height*width),stream=str(path),stream_sha256=digest(path),
                             **{args.mode+"_seconds":time.perf_counter()-start},**row))
            print(args.mode,args.setting,source,size,flush=True)
    csv_write(root/(args.mode+".csv"), rows)
    (root/(args.mode+"-receipt.json")).write_text(json.dumps(dict(**receipt,pid=os.getpid(),rows=len(rows),
         table_sha256=digest(root/(args.mode+".csv")), container="local MSI1, official latent and hyperlatent rANS",
         wrapper_sha256=digest(Path(__file__))),indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
