"""Verify the archived five-rate AEIC-SE panel and bind it to the current Kodak sources."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
WORK = ROOT / "work/weekly-1210-codecs/aeic"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    previous = args.archive / "results/kodak24"
    refs = ROOT / "experiments/kodak_style_routes/full24/input/sources"
    with (previous/"per-image.csv").open(encoding="utf-8-sig",newline="") as f:
        old = list(csv.DictReader(f))
    rows, checks = [], {}
    for level in (2,4,8,16,32):
        setting = f"ft{level}"
        directory = previous/setting
        spec = json.loads((directory/"spec.json").read_bytes())
        enc,dec = [json.loads((directory/(name+".json")).read_bytes()) for name in ("encode","decode")]
        assert enc["completed_images"]==dec["completed_images"]==24
        assert spec["separate_encoder_decoder_processes"] and not spec["original_image_color_correction"]
        assert sha(args.archive/"work/models"/spec["checkpoint"])==spec["checkpoint_sha256"]
        by_name = [{Path(r["image"]).stem:r for r in record["images"]} for record in (enc,dec)]
        batch = [r for r in old if int(r["lambda_rate"])==level]
        assert {r["image"] for r in batch}=={f"kodim{i:02}" for i in range(1,25)} and len(batch)==24
        checks[setting] = {k:sha(directory/(k+".json")) for k in ("encode","decode","spec")}
        checks[setting].update(checkpoint_sha256=spec["checkpoint_sha256"],upstream=spec["source"]["commit"])
        for r in batch:
            s = r["image"]
            ref,rec,bit = refs/(s+".png"),directory/"rec"/(s+".png"),directory/"bin"/(s+".bin")
            n = bit.stat().st_size
            h,w,payload = struct.unpack(">III",bit.read_bytes()[:12])
            assert w*h==393216 and payload+12==n==int(r["bitstream_bytes"])
            assert (w,h)==(int(r["width"]),int(r["height"]))
            assert sha(ref)==r["reference_sha256"]==by_name[0][s]["input_sha256"]
            assert sha(bit)==r["bitstream_sha256"]==by_name[0][s]["bitstream_sha256"]==by_name[1][s]["bitstream_sha256"]
            assert sha(rec)==r["decoded_sha256"]==by_name[1][s]["output_sha256"]
            bpp=8*n/(w*h)
            assert abs(bpp-float(r["actual_bpp"]))<1e-12
            with Image.open(ref) as left, Image.open(rec) as right:
                assert left.size==right.size==(w,h)
                diff = np.asarray(left.convert("RGB"),dtype=np.float64)-np.asarray(right.convert("RGB"),dtype=np.float64)
            psnr = 10*np.log10(255**2/np.mean(diff**2))
            assert abs(psnr-float(r["psnr_db"]))<1e-8
            img,stream = WORK/"decoded"/setting/rec.name,OUT/"streams"/setting/bit.name
            for src,dst in ((rec,img),(bit,stream)):
                dst.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src,dst)
                assert sha(src)==sha(dst)
            rows.append(dict(source=s,codec="AEIC-SE",setting=setting,width=w,height=h,
                             stream_bytes=n,header_bytes=12,bpp=bpp,stream_sha256=sha(bit),
                             image=img.relative_to(ROOT).as_posix(),reference=ref.relative_to(ROOT).as_posix(),
                             stream=stream.relative_to(ROOT).as_posix(),image_sha256=sha(img),
                             reference_sha256=sha(ref),psnr_db=psnr,archive_lpips_alex=r["lpips_alex"],
                             archive_dists=r["dists"],archive_ms_ssim_rgb=r["ms_ssim"]))
    with (OUT/"per-image.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"archive-receipt.json").write_text(json.dumps(checks,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
