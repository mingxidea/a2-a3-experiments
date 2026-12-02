"""Trace scale-index disagreement in the discarded GPU pilot."""
from pathlib import Path
import json
import math
import struct
import numpy as np
from PIL import Image
import torch
from compressai.zoo import bmshj2018_hyperprior

P=Path(__file__).resolve().parent
header=struct.Struct(">4sBIIIII")
suspects=[("kodim03--Line",4),("kodim03--Line",7),("kodim03--Pop_Art",5),
          ("kodim13--Line",5),("kodim13--Line",6)]
results=[]
with torch.inference_mode():
    for key,q in suspects:
        m=bmshj2018_hyperprior(quality=q,metric="mse",pretrained=True).eval().cuda()
        indices=[]
        original=m.gaussian_conditional.build_indexes
        def track(scales):
            inds=original(scales)
            indices.append(inds.detach().clone())
            return inds
        m.gaussian_conditional.build_indexes=track
        x=torch.from_numpy(np.array(Image.open(P/"targets"/(key+".png")).convert("RGB"))).permute(2,0,1).unsqueeze(0).cuda().float()/255
        forward=m(x)["x_hat"].clamp(0,1)
        tx=m.compress(x)
        e=m.decompress(tx["strings"],tx["shape"])["x_hat"]
        data=(P/"decoded"/key/f"hyperprior-{q}.bin").read_bytes()
        _,_,_,_,sy,sx,n=header.unpack_from(data);body=data[header.size:]
        y,z=body[:n],body[n:]
        pilot=m.decompress([[y],[z]],(sy,sx))["x_hat"]
        assert len(indices)==3
        a,b,c=indices
        rgb=lambda t:t[0].mul(255).round().byte().permute(1,2,0).cpu().numpy()
        rows=dict(source_style=key,quality=q,new_encode_decode_indexes_differ=int((a!=b).sum()),
             recreated_encoder_vs_pilot_decoder_indexes_differ=int((a!=c).sum()),
             recreated_y_equals_archived_y=tx["strings"][0][0]==y,
             recreated_z_equals_archived_z=tx["strings"][1][0]==z,
             max_forward_vs_new_decoded=float((forward-e).abs().max()),
             max_forward_vs_old_stream=float((forward-pilot).abs().max()),
             pixel_diff_vs_archived_gpu_png=int(np.count_nonzero(rgb(pilot)!=np.array(Image.open(P/"decoded"/key/f"hyperprior-{q}.png")))))
        for metric in ("max_forward_vs_new_decoded", "max_forward_vs_old_stream"):
            if not math.isfinite(rows[metric]):
                rows[metric] = None
                rows[metric+"_nonfinite"] = True
        results.append(rows)
print(json.dumps(results,allow_nan=False))
