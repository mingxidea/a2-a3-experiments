"""Fresh batch encode and independent decode using the exact archived AEIC CLI and protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
WORK=ROOT/"work/weekly-1210-codecs/aeic"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path,help="Directory containing results/kodak24")
    parser.add_argument("workspace",type=Path,help="Original workspace containing work/repos and outputs/aeic-repro")
    parser.add_argument("--rate",type=int,default=8,choices=(2,4,8,16,32))
    args=parser.parse_args()
    name=f"ft{args.rate}"
    old=args.archive/"results/kodak24"/name
    spec=json.loads((old/"spec.json").read_bytes())
    cli=args.workspace/"outputs/aeic-repro/aeic_cli.py"
    assert sha(cli)==spec["cli_sha256"]
    for filename,digest in spec["source"]["python_sources"].items():
        assert sha(args.workspace/"work/repos/AEIC"/filename.replace("\\","/"))==digest
    run=WORK/("locked-"+name)
    run.mkdir(parents=True,exist_ok=True)
    refs=ROOT/"experiments/kodak_style_routes/full24/input/sources"
    py=args.workspace/"work/envs/aeic-win/Scripts/python.exe"
    shared=["--workspace",str(args.workspace),"--checkpoint",str(args.rate),"--precision","fp32","--numerics","fp32",
            "--vae-tile-size","160","--unet-tile-size","192","--unet-tile-overlap","64","--debug"]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",PYTHONIOENCODING="utf-8")
    # Separate processes. Only the saved files and shared decoder weights are available to the decoder.
    for action,source,dest in (("encode-batch",refs,run/"bin"),("decode-batch",run/"bin",run/"rec")):
        with (run/(action+".log")).open("wb") as log:
            subprocess.run([str(py),"-B",str(cli),action,*shared,"--input",str(source),"--output",str(dest),
                            "--metrics-json",str(run/(action+".json"))],cwd=ROOT,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    receipt=dict(setting=name,cli_sha256=sha(cli),checkpoint_sha256=spec["checkpoint_sha256"],
                 bitstream_matches=0,png_matches=0,source_count=24)
    for i in range(1,25):
        s=f"kodim{i:02}"
        for directory,ext,key in (("bin","bin","bitstream_matches"),("rec","png","png_matches")):
            f=Path(directory)/(s+"."+ext)
            receipt[key]+=int(sha(old/f)==sha(run/f))
    assert receipt["bitstream_matches"]==receipt["png_matches"]==24,receipt
    # Optional audit of the migrated CLI if that diagnostic run exists on disk.
    other=WORK/("replay-"+name)
    if len(list((other/"rec").glob("*.png")))==24:
        errors=[]
        for f in sorted((other/"rec").glob("*.png")):
            with Image.open(f) as im,Image.open(old/"rec"/f.name) as ref:
                errors.append(np.abs(np.asarray(im,dtype=float)-np.asarray(ref,dtype=float)).mean())
        receipt["migrated_cli_diagnostic"]=dict(identical_pngs=sum(sha(p)==sha(old/"rec"/p.name)
                for p in (other/"rec").glob("*.png")),mean_absolute_rgb_difference_8bit=float(np.mean(errors)))
    (OUT/"replay-receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
