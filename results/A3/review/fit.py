"""Run the archived neutral Stage 1 sender, changing only content dimension and output precision."""
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from experiment import WORK,CLOUD,SOURCES,RX,packet

def main():
    fits=WORK/"fits"
    fits.mkdir(exist_ok=True)
    data=[]
    for src in SOURCES:
        h,_,_=packet.read_packet(RX/f"content/{src}.vup")
        image=Path(os.environ["VAA_CODE_ROOT"])/f"input/sources/{src}.png"
        data.append(dict(source_id=src,job_id=src,condition="neutral",image=str(image),
            source_sha256=packet.file_sha256(image),caption=h["caption"],
            receiver_width=h["width"],receiver_height=h["height"]))
    manifest=fits/"sources.jsonl"
    manifest.write_text("".join(json.dumps(r)+"\n" for r in data))
    for k in (8192,4096):
        out=fits/f"sender-{k}"
        if not all((out/f"{s}__s42__q32.vup").exists() for s in SOURCES):
            subprocess.run([sys.executable,"-u","-m","style_condition.phase2_codec","send",
                "--backend","qwen-image","--model",str(CLOUD/"vaa-r5/models/Qwen-Image"),
                "--upstream",str(CLOUD/"vaa-r5/src/upstream"),"--vaa",str(CLOUD/"omni22-cfg-trial-20261120/runtime"),
                "--manifest",str(manifest),"--out",str(out),"--expected-identity",h["shared_model"],
                "--rank","1","--vector-size",str(k),"--bits","32","--updates","200",
                "--sender-seed","42","--seeds","42","--denoise-steps","30","--lr","0.015"],check=True)
        for src in SOURCES:
            meta,v,_=packet.read_packet(out/f"{src}__s42__q32.vup")
            assert meta["size"]==k and meta["bits"]==32
            np.save(fits/f"{src}-{k}.npy",v)

if __name__=="__main__":
    main()
