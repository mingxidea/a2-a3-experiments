"""Fixed 1/8 linear scale, CompressAI MSE q1, original-size reconstruction.
Pad on the right/bottom by edge replication to the entropy model's 64-pixel grid.
The CAS1 header carries original and *unpadded* content sizes. The receiver infers
padding from those sizes and crops it before bicubic upsampling.
"""
import argparse
import csv
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", type=Path, required=True, help="Archive containing learned24.py and experiments/")
parser.add_argument("--divisor", type=int, default=8)
parser.add_argument("--phase", choices=("encode","decode"))
a = parser.parse_args()
if a.phase is None:
    for phase in ("encode","decode"):
        subprocess.run([sys.executable, "-B", __file__, "--archive", str(a.archive), "--divisor", str(a.divisor), "--phase", phase], check=True)
    sys.exit(0)

import compressai
import torch
from compressai.zoo import image_models
from compressai.zoo.image import model_urls
torch.use_deterministic_algorithms(True)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
compressai.set_entropy_coder("ans")
spec = importlib.util.spec_from_file_location("archived", a.archive/"learned24.py")
arch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arch)
relref = Path("experiments/kodak_style_routes/full24/input/sources")
rows = []
scale = 1/a.divisor
with torch.inference_mode():
    for codec in arch.MODELS:
        digest = arch.sha(Path(torch.hub.get_dir())/"checkpoints"/Path(model_urls[codec]["mse"][1]).name)
        assert digest.startswith(Path(model_urls[codec]["mse"][1]).name.split("-")[-1].split(".")[0])
        model = image_models[codec](quality=1,metric="mse",pretrained=True).cpu().eval()
        model.update(force=True)
        for i in range(1,25):
            src = f"kodim{i:02}"
            ref = a.archive/relref/(src+".png")
            with Image.open(ref) as im:
                original = im.size
                size = tuple(round(v/a.divisor) for v in original)
                padded = tuple((v+63)//64*64 for v in size)
                small = im.convert("RGB").resize(size,Image.Resampling.BICUBIC)
            setting = f"s1of{a.divisor}_q1"
            base = Path("extension-assets") / "learned" / codec / setting / src
            stream = base.with_suffix(".bin")
            image = base.with_suffix(".png")
            p = HERE/stream
            if a.phase == "encode":
                x = torch.from_numpy(np.array(small)).permute(2,0,1)[None].float()/255
                x = torch.nn.functional.pad(x,(0,padded[0]-size[0],0,padded[1]-size[1]),mode="replicate")
                arch.packet(p,codec,1,original,size,model.compress(x))
            else:
                strings,shape = arch.read_packet(p,codec,1,original,size)
                x = model.decompress(strings,shape)["x_hat"][0]
                assert tuple(x.shape) == (3,padded[1],padded[0]) and torch.isfinite(x).all()
                x = x[:,:size[1],:size[0]].clamp(0,1).mul(255).round().byte().permute(1,2,0).numpy()
                Image.fromarray(x).resize(original,Image.Resampling.BICUBIC).save(HERE/image)
                rows.append(dict(source=src,base_codec=codec,codec=codec+"_resampled",setting=setting,
                    variant="a5_resampled",scale=scale,image=image.as_posix(),reference=(relref/ref.name).as_posix(),stream=stream.as_posix(),
                    sha256=arch.sha(HERE/image),reference_sha256=arch.sha(ref),bitstream_sha256=arch.sha(p),bitstream_bytes=p.stat().st_size,
                    bpp=p.stat().st_size*8/(original[0]*original[1]),checkpoint_sha256=digest,width=original[0],height=original[1],
                    coded_width=size[0],coded_height=size[1],padded_width=padded[0],padded_height=padded[1],decode_pid=os.getpid()))
        print(a.phase,codec,"pid",os.getpid(),flush=True)
if rows:
    with (HERE/f"extension_learned_{a.divisor}.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print("max_bpp",max(r["bpp"] for r in rows))
