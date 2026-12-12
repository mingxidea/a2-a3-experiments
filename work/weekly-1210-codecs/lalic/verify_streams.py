"""Verify every recorded LALIC file and replay selected packets in a fresh process."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from codec import ROOT, WORK, RESULTS, cpu_operator, load_model, sha, unpack


def verify_panel():
    torch.set_num_interop_threads(1)
    samples=[]
    records=[]
    for t in sorted(RESULTS.glob("per-image*.csv")):
        with t.open(encoding="utf8", newline="") as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=24:
            continue
        assert len({r["source"] for r in rows})==24
        for r in rows:
            for p,k in (("stream","stream_sha256"),("image","image_sha256"),("reference","reference_sha256")):
                assert sha(ROOT/r[p])==r[k],(r["source"],p)
            binary=(ROOT/r["stream"]).read_bytes()
            q,w,h,iw,ih,shape,components,lengths=unpack(binary)
            assert tuple(map(int,(r["width"],r["height"],r["internal_width"],r["internal_height"])))==(w,h,iw,ih)
            assert len(binary)==int(r["stream_bytes"]) and float(r["bpp"])==8*len(binary)/(w*h)
            assert sum(lengths)==int(r["payload_bytes"]) and len(binary)-sum(lengths)==int(r["container_overhead"])
            for col in ("image","reference"):
                with Image.open(ROOT/r[col]) as image: assert image.size==(w,h)
        samples.append(next(r for r in rows if r["source"]=="kodim01"))
        records.append(dict(setting=rows[0]["setting"],images=24,ledger_sha256=sha(t)))
    replay=[]
    with torch.inference_mode():
        loaded={}
        for sample in samples:
            meta=json.loads((RESULTS/f"{sample['setting']}-receipt.json").read_bytes())
            torch.set_num_threads(meta["timing_threads"])
            binary=(ROOT/sample["stream"]).read_bytes()
            q,w,h,iw,ih,shape,components,_=unpack(binary)
            if q not in loaded:
                loaded[q]=load_model(WORK/f"lalic-q{q}.pth",cpu_operator())
            padded_w,padded_h=iw+(-iw)%128,ih+(-ih)%128
            x,y=(padded_w-iw)//2,(padded_h-ih)//2
            rx=loaded[q].decompress(components,shape)["x_hat"].clamp(0,1)
            rgb=np.round(rx[0,:,y:y+ih,x:x+iw].permute(1,2,0).numpy()*255).astype("uint8")
            if (iw,ih)!=(w,h):
                rgb=np.array(Image.fromarray(rgb).resize((w,h),Image.Resampling.BICUBIC))
            with Image.open(ROOT/sample["image"]) as official:
                abs_error=np.abs(rgb.astype(np.int16)-np.array(official.convert("RGB"),dtype=np.int16))
            replay.append(dict(setting=sample["setting"], source=sample["source"],
                               max_rgb8_error=int(abs_error.max()),different_rgb8_components=int((abs_error!=0).sum())))
    receipt={"panels":records,"fresh_process_byte_bound_decode":replay,
             "pixel_identical":sum(row["max_rgb8_error"]==0 for row in replay)}
    assert all(r["max_rgb8_error"]<=1 for r in replay),replay
    (RESULTS/"packet-audit.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(receipt)


if __name__=="__main__":
    verify_panel()


