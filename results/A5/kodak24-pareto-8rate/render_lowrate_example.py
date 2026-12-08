"""Render the frozen Kodak01 receiver outputs alongside the strict-budget codec settings."""
import argparse
import csv
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

STYLES = ["Vector","Pop_Art","LEGO","Line","Poly","Origami","Oil_Painting","3D_Chibi","Rick_Morty","Ghibli"]
NAMES = {"vtm_yuv444":"VVC · VTM 4:4:4","mbt2018":"CompressAI · MBT2018","cheng2020-anchor":"CompressAI · Cheng2020 Anchor"}

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default="C:/Windows/Fonts/msyh.ttc")
    parser.add_argument("--repo", type=Path, help="Accepted for compatibility with the archived command.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    gallery = root.parent / "a3-lowrate-images"
    rows = {(r["tag"],r["style"]): r for r in read(gallery / "images.csv")}
    def panel(path, digest, label, details):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(str(path))
        return (path,label,details)
    reference = panel(gallery/"kodim01.png",rows["R015","Vector"]["reference_sha256"],"Kodak01 原照","768 × 512")
    def ours(tag,style):
        r = rows[tag,style]
        return panel(gallery/r["gallery_image"],r["image_sha256"],"A3 · "+style.replace("_"," "),
                     f"预装 {r['installed_bytes']} 字节 · {float(r['installed_bpp']):.8f} bpp")
    def render(dst,title,subtitle,panels,cols,width):
        height=width*2//3
        gap=20
        image_top=70
        pitch=height+image_top+gap
        canvas=Image.new("RGB",(cols*(width+gap)+gap,112+((len(panels)+cols-1)//cols)*pitch),"#f7f6f1")
        d=ImageDraw.Draw(canvas)
        def caption(x,y,t,size,fill):
            d.text((x,y),t,fill=fill,font=ImageFont.truetype(args.font,size))
        caption(gap,12,title,35,"#17282b")
        caption(gap,64,subtitle,21,"#405756")
        for i,(file,label,detail) in enumerate(panels):
            x=gap+(i%cols)*(width+gap); y=110+(i//cols)*pitch
            caption(x,y,label,27,"#17282b"); caption(x,y+37,detail,19,"#405756")
            with Image.open(file) as im:
                assert im.size==(768,512)
                canvas.paste(im.convert("RGB").resize((width,height),Image.Resampling.LANCZOS),(x,y+image_top))
        canvas.save(dst)
    selected=read(root/"table2_budget_slices_8rate.csv")
    decoded=read(root/"extension_scored.csv")
    panels=[reference,ours("R015","Vector"),ours("R015","Oil_Painting")]
    for codec,name in NAMES.items():
        c,=[x for x in selected if float(x["budget"])==.015 and x["metric"]=="dino_mix" and x["codec"]==codec]
        r,=[x for x in decoded if x["source"]=="kodim01" and x["base_codec"]==codec and x["setting"]==c["setting"]]
        panels.append(panel(root/r["image"],r["sha256"],name,f"{r['setting']} · {r['bitstream_bytes']} 字节 · {float(r['bpp']):.8f} bpp"))
    render(root/"kodim01_at_0015.png","Kodak01 · 0.015 bpp 预算下的接收图",
           "上排为原照与 A3 的两种目标风格，下排为原照编码器。每张图标注其实际码率。",panels,3,510)
    for tag in ("R015","R020"):
        render(gallery/(tag+".jpg"),"Kodak01 · A3R3 New10 十种风格 · "+tag,
               "同一原照，同一目标预算。图注为风格已预装时的完整传输字节与实际 bpp。",[ours(tag,s) for s in STYLES],5,365)

if __name__=="__main__":
    main()

