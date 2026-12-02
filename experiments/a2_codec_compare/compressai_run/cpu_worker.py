"""Encode and verify CompressAI scale hyperprior with deterministic single-thread CPU."""
import csv
import hashlib
import json
import os
from pathlib import Path
import struct

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from compressai.zoo import bmshj2018_hyperprior

HERE = Path(__file__).resolve().parent
HEADER = struct.Struct(">4sBIIIII")


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    images = sorted((HERE / "targets").glob("*.png"))
    assert len(images) == 9
    with torch.inference_mode():
        for q in range(1,9):
            model = bmshj2018_hyperprior(quality=q, metric="mse", pretrained=True).cpu().eval()
            for path in images:
                original = np.array(Image.open(path).convert("RGB"))
                x = torch.from_numpy(original).permute(2,0,1).unsqueeze(0).float()/255
                h,w = x.shape[-2:]
                padded = F.pad(x,(0,(-w)%64,0,(-h)%64))
                reference = model(padded)["x_hat"].clamp(0,1)
                packet = model.compress(padded)
                y,z = (group[0] for group in packet["strings"])
                dest = HERE / "decoded-cpu" / path.stem / f"hyperprior-{q}.bin"
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(HEADER.pack(b"BHP1",q,w,h,*packet["shape"],len(y))+y+z)
                data = dest.read_bytes()
                magic,decoded_q,dw,dh,sy,sx,n = HEADER.unpack_from(data)
                assert (magic,decoded_q,dw,dh)==(b"BHP1",q,w,h)
                body=data[HEADER.size:]
                rec = model.decompress([[body[:n]],[body[n:]]],(sy,sx))["x_hat"].clamp(0,1)
                error=(rec-reference).abs()
                quant = lambda t:t[0,:,:h,:w].mul(255).round().byte().permute(1,2,0).numpy()
                rgb = quant(rec)
                delta8 = np.abs(quant(reference).astype(np.int16)-rgb.astype(np.int16))
                metrics = dict(forward_max_error=float(error.max()),forward_mean_abs_error=float(error.mean()),
                               forward_u8_max_error=int(delta8.max()),different_u8_count=int(np.count_nonzero(delta8)))
                if metrics["forward_max_error"] > 2e-5 or delta8.max() > 1:
                    raise RuntimeError((path.name,q,metrics))
                Image.fromarray(rgb).save(dest.with_suffix(".png"))
                size=dest.stat().st_size
                receipt=dict(method="bmshj2018-hyperprior",setting=q,bytes=size,bpp=8*size/(w*h),
                             sha256=hashlib.sha256(data).hexdigest(),width=w,height=h,**metrics)
                dest.with_suffix(".json").write_text(json.dumps(receipt))
            print("verified quality",q,flush=True)

if __name__=="__main__":main()
