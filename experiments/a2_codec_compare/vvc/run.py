"""Prepare VVenC inputs locally, run remote encoder, then decode transmitted .266 files locally."""
import argparse,csv,hashlib,json,os,shutil,subprocess,tarfile,tempfile,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CASES=[(f"kodim{i:02d}",s) for i in (3,13,23) for s in ("Line","Pop_Art","Pixel")]
def ffmpeg():
    return os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "E:/Softwares/CutPut/CapCut/8.2.0.3462/ffmpeg.exe"
def convert(args):
    subprocess.run([ffmpeg(),"-v","error","-y",*map(str,args)],check=True)
def prepare(dst):
    from PIL import Image
    with (ROOT/"results/A2/per-image.csv").open(encoding="utf-8-sig") as f:
        rows={(r["source"],r["style"]):r for r in csv.DictReader(f)}
    index=[]
    with tempfile.TemporaryDirectory() as tmp,tarfile.open(dst,"w:gz",compresslevel=1) as out:
        tmp=Path(tmp)
        for source,style in CASES:
            img=ROOT/f"results/A2/outputs/{source}/{style}.png"
            row=rows[source,style]
            assert hashlib.sha256(img.read_bytes()).hexdigest()==row["output_sha256"]
            with Image.open(img) as im:w,h=im.size
            name=f"{source}--{style}"
            raw=tmp/(name+".yuv")
            convert(["-i",img,"-vf","scale=out_color_matrix=bt709:out_range=tv","-an","-frames:v","1","-pix_fmt","yuv420p","-f","rawvideo",raw])
            assert raw.stat().st_size==w*h*3//2
            out.add(raw,arcname=raw.name)
            index.append(dict(name=name,w=w,h=h,targets=[int(row[k]) for k in ("installed_bytes","first_use_bytes")]))
        arch=ROOT/"backups/retirement-20261128"
        key="2d0e46409083d4b72eac9549b3e4bba6ebbcbe5b75e9b92333afa880b9b21c43"
        part=next(x for x in json.loads((arch/"index.json").read_bytes())["parts"] if key in x["members"])
        with tarfile.open(arch/part["name"]) as t:data=t.extractfile(key).read()
        assert hashlib.sha256(data).hexdigest()==key
        (tmp/"vvencapp").write_bytes(data)
        (tmp/"inputs.json").write_text(json.dumps(index))
        for n in ("vvencapp","inputs.json"):out.add(tmp/n,arcname=n)
        out.add(__file__,arcname="run.py")
def encode(row):
    d=HERE/"streams"/row["name"]
    d.mkdir(parents=True,exist_ok=True)
    sizes={}
    def measure(q):
        if q not in sizes:
            path=d/f"qp{q}.266"
            subprocess.run([str(HERE/"vvencapp"),"-i",str(HERE/(row["name"]+".yuv")),"-s",f'{row["w"]}x{row["h"]}',"-r","1","-f","1","-q",str(q),"--preset","medium","-t","2","-o",str(path)],stdout=subprocess.DEVNULL,check=True)
            sizes[q]=path.stat().st_size
        return sizes[q]
    for target in row["targets"]:
        low,high=1,63
        while low<=high:
            q=(low+high)//2
            if measure(q)>target:low=q+1
            else:high=q-1
    print(row["name"],sizes,flush=True)
def remote():
    rows=json.loads((HERE/"inputs.json").read_bytes())
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(encode,rows))
    with zipfile.ZipFile(HERE/"streams.zip","w") as z:
        for p in sorted((HERE/"streams").glob("*/*.266")):z.write(p,p.relative_to(HERE))
def decode(archive):
    from PIL import Image
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for source,style in CASES:
            prefix=f"streams/{source}--{style}/"
            with Image.open(ROOT/f"results/A2/outputs/{source}/{style}.png") as im:w,h=im.size
            for n in sorted(z.namelist()):
                if not n.startswith(prefix):continue
                p=HERE/n
                p.parent.mkdir(exist_ok=True,parents=True)
                p.write_bytes(z.read(n))
                dst=p.with_suffix(".png")
                convert(["-f","vvc","-i",p,"-vf","scale=in_color_matrix=bt709:in_range=tv:out_range=pc","-pix_fmt","rgb24","-frames:v","1",dst])
                with Image.open(dst) as im:assert im.size==(w,h)
                size=p.stat().st_size
                rows.append(dict(source=source,style=style,setting=int(p.stem[2:]),bpp=8*size/(w*h),bytes=size,stream=p.relative_to(ROOT).as_posix(),image=dst.relative_to(ROOT).as_posix()))
    assert {(r["source"],r["style"]) for r in rows}==set(CASES)
    with (HERE/"scores.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare","remote","decode"))
    parser.add_argument("file",nargs="?")
    a=parser.parse_args()
    if a.mode=="prepare":prepare(a.file)
    elif a.mode=="remote":remote()
    else:decode(a.file)
