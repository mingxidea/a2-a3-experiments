"""Build rate-quality comparisons from real streams and per-image evaluations."""
import csv
import hashlib
import json
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from PIL import Image, ImageDraw, ImageFont
from score import HERE, ROOT, paths

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (HERE/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def collect():
    caches = [json.loads((HERE/f"scores/{metric}.json").read_bytes())
              for metric in ("liqe","qualiclip","qrealign","csd","clip","fr","lpips")]
    frozen = {(r["source"],r["style"]):r for r in read(ROOT/"results/A2/per-image.csv")}
    data = []
    for src, sty, bits, img, orig, sha in paths():
        old = frozen[src,sty]
        pre = json.loads(img.with_suffix(".json").read_bytes())
        base = json.loads((ROOT/f"results/A2/outputs/{src}/{sty}.json").read_bytes())
        assert all(pre[k] == base[k] for k in ("seed","cfg","denoise_steps","style_sha256",
                   "layers","positive_prompt","content_gain","style_gain","code_sha256","output_size"))
        assert pre["runtime"]["shared_model"] == base["runtime"]["shared_model"]
        if bits == 8:
            assert sha == old["output_sha256"]
            stream = ROOT/f"results/A2/streams/{src}/{sty}.installed.bin"
            cold = stream.with_name(f"{sty}.first-use.bin")
        else:
            folder = HERE.parent/"minimal-demo" if src == "kodim23" else HERE/src/sty
            stream = folder/f"Q{bits}.installed.bin"
            cold = folder/f"Q{bits}.first-use.bin"
            rate = next(r for r in json.loads((folder/"rates.json").read_bytes()) if r["bits"]==bits)
            assert rate["exact_round_trip"] and stream.stat().st_size == rate["installed_bytes"]
        metrics = {}
        for cache in caches:
            metrics.update(cache[f"{src}/{sty}/{sha}"])
        if bits == 8:
            for k,tol in {"liqe":.02,"qualiclip":.005,"qrealign":.01,"csd":.002,"target_rank":0}.items():
                assert abs(metrics[k]-float(old[k])) <= tol, (src,sty,k,metrics[k],old[k])
        with Image.open(orig) as im:
            w,h = im.size
        assert [w,h] == pre["output_size"]
        data.append(dict(cohort="demo" if src=="kodim23" else "nine",source=src,style=sty,bits=bits,
            installed_bytes=stream.stat().st_size,bpp=8*stream.stat().st_size/(w*h),
            first_use_bpp=8*cold.stat().st_size/(w*h),**metrics,
            image=img.relative_to(ROOT).as_posix(),sha256=sha,stream=stream.relative_to(ROOT).as_posix(),
            stream_sha256=digest(stream)))
    assert len(data)==30
    # The follow-up review owns the expanded CSV once that experiment has been scored.
    if not (HERE.parent / "a3-points.csv").exists():
        write("a3-points.csv",data)
    return data

def baselines(sources):
    pkg = ROOT/"deliverables/Kodak24原照全量报告"
    index = {r["original_path"]:pkg/r["package_path"] for r in read(pkg/"data/asset-index.csv")}
    points = []
    for r in read(pkg/"report/measurements.csv"):
        if r["track"]!="A" or r["source"] not in sources:
            continue
        for key, sha in (("decoded_path","sha256"),("bitstream_path","bitstream_sha256"),("source_path","source_sha256")):
            assert digest(index[r[key]]) == r[sha]
        size=index[r["bitstream_path"]].stat().st_size
        assert abs(size*8/(int(r["width"])*int(r["height"]))-float(r["bpp"])) < 1e-9
        points.append(dict(source=r["source"],codec=r["codec"],setting=r["setting"],
            **{k:float(r[k]) for k in ("bpp","liqe","qualiclip","qrealign","psnr","ssim")},
            image_sha256=r["sha256"],bytes=size))
    assert len(points)==21*len(sources)
    write("codec-points.csv",points)
    return points

def summarize(data,codecs):
    summary, nearest = [], []
    for group in ("demo","nine"):
        for bits in (3,4,8):
            rows=[r for r in data if r["cohort"]==group and r["bits"]==bits]
            summary.append(dict(cohort=group,bits=bits,n=len(rows),
                **{k:mean(r[k] for r in rows) for k in ("bpp","first_use_bpp","liqe","qualiclip","qrealign","csd","clip_i","psnr_db","ssim","lpips")},
                top1=sum(r["target_rank"]==1 for r in rows)))
            for r in rows:
                for method in sorted({p["codec"] for p in codecs}):
                    available=[p for p in codecs if p["source"]==r["source"] and p["codec"]==method]
                    point=min(available,key=lambda p:abs(r["bpp"]-p["bpp"]))
                    nearest.append(dict(cohort=group,style=r["style"],bits=bits,a3_bpp=r["bpp"],
                        a3_liqe=r["liqe"],a3_qrealign=r["qrealign"],**point,
                        rate_gap_pct=100*(point["bpp"]/r["bpp"]-1)))
    write("averages.csv",summary)
    write("nearest-codec.csv",nearest)
    return summary

def plot(data,codecs,summary):
    plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"axes.edgecolor":"#8796a6","axes.labelcolor":"#182c42","pdf.fonttype":42})
    fig,axes=plt.subplots(2,2,figsize=(12,7.7),sharex=True,sharey="row")
    methods=[("vtm_yuv444","VTM 4:4:4","#2860df","o"),("mbt2018","mbt2018","#137e74","s"),
             ("cheng2020-anchor","cheng2020-anchor","#7949c5","^")]
    for col,group in enumerate(("demo","nine")):
        sources={r["source"] for r in data if r["cohort"]==group}
        for row,metric in enumerate(("liqe","qrealign")):
            ax=axes[row,col]
            for method,label,color,mark in methods:
                sets=defaultdict(list)
                for p in codecs:
                    if p["source"] in sources and p["codec"]==method:
                        sets[p["setting"]].append(p)
                assert all(len(v)==len(sources) for v in sets.values())
                xy=sorted((mean(p["bpp"] for p in v),mean(p[metric] for p in v)) for v in sets.values())
                ax.plot(*zip(*xy),color=color,marker=mark,ms=4,lw=1.8,label=label)
            for s in [s for s in summary if s["cohort"]==group]:
                b=s["bits"]; c="#c32d35" if b!=8 else "#70471e"
                ax.scatter(s["bpp"],s[metric],color=c,marker="*" if b!=8 else "D",
                           s=145 if b!=8 else 55,edgecolors="white",lw=.7,zorder=4,
                           label={3:"A3 Q3 / Q4",4:"_nolegend_",8:"A2 Q8"}[b])
                ax.annotate(f"Q{b}",(s["bpp"],s[metric]),xytext=(0,-17 if b!=4 else 9),
                            textcoords="offset points",ha="center",fontsize=9,color=c,weight="bold")
            ax.set_xscale("log")
            ax.set_ylim((.9,5.25) if row==0 else (.27,1.025))
            ax.xaxis.set_major_locator(FixedLocator([.015,.03,.06,.12,.25,.5,1,2]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.grid(True,color="#dce4ea",lw=.75);ax.set_axisbelow(True)
            if row==0: ax.set_title(["双鹦鹉 · Pixel","A2 强样本 · 3 张原照 × 各 3 种风格"][col],weight="bold",pad=12)
            if col==0: ax.set_ylabel(["LIQE（1–5）","Q-ReAlign（0–1）"][row])
            if row==1: ax.set_xlabel("单图 bpp（对数坐标）")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.985),ncol=5,frameon=False)
    fig.subplots_adjust(top=.86,bottom=.14,left=.085,right=.98,wspace=.12,hspace=.18)
    fig.text(.085,.035,"曲线为原照直接编码的实测档位。风格点计入内容包与 6 B 请求，风格库已预装。右列按相同源图等权平均。",fontsize=9)
    fig.savefig(HERE/"rate-quality.png",dpi=180)
    fig.savefig(HERE/"rate-quality.pdf")
    plt.close(fig)

def gallery(data):
    font=ImageFont.truetype("arial.ttf",17)
    cases=list(dict.fromkeys((r["source"],r["style"]) for r in data if r["cohort"]=="nine"))
    canvas=Image.new("RGB",(1440,465),(246,247,249));draw=ImageDraw.Draw(canvas)
    for i,(src,sty) in enumerate(cases):
        x=(i%3)*480;y=(i//3)*155
        draw.text((x+4,y+2),f"{src}   /   {sty}",font=font,fill="#243345")
        for j,b in enumerate((8,4,3)):
            r=next(row for row in data if (row["source"],row["style"],row["bits"])==(src,sty,b))
            with Image.open(ROOT/r["image"]) as im:
                im.thumbnail((157,104),Image.Resampling.LANCZOS)
                canvas.paste(im,(x+160*j+(160-im.width)//2,y+26))
            draw.text((x+160*j+58,y+131),f"Q{b}",font=font,fill="#33475a")
    canvas.save(HERE/"nine-styles.jpg",quality=94)

def plot_other(summary,codecs,data):
    fig,axes=plt.subplots(2,3,figsize=(12,6.7))
    selected={r["source"] for r in data if r["cohort"]=="nine"}
    nine=sorted((r for r in summary if r["cohort"]=="nine"),key=lambda r:r["bpp"])
    for ax,(metric,label,codec_key) in zip(axes.flat,[
            ("qualiclip","QualiCLIP ↑","qualiclip"),("psnr_db","PSNR（dB）↑","psnr"),
            ("ssim","SSIM ↑","ssim"),("csd","目标风格 CSD ↑",None),
            ("clip_i","原照 CLIP-I ↑",None),("lpips","原照 LPIPS ↓",None)]):
        if codec_key:
            for code,col,mk in (("vtm_yuv444","#2860df","o"),("mbt2018","#137e74","s"),("cheng2020-anchor","#7949c5","^")):
                sets=defaultdict(list)
                for r in codecs:
                    if r["source"] in selected and r["codec"]==code:
                        sets[r["setting"]].append(r)
                xy=sorted((mean(p["bpp"] for p in rs),mean(p[codec_key] for p in rs)) for rs in sets.values())
                ax.plot(*zip(*xy),color=col,marker=mk,ms=3,lw=1.6,label={"vtm_yuv444":"VTM 4:4:4"}.get(code,code))
        for r in nine:
            b=r["bits"]
            ax.scatter(r["bpp"],r[metric],s=96 if b<8 else 44,marker="*" if b<8 else "D",
                       c="#c32d35" if b<8 else "#70471e",zorder=5,label=f"Q{b}")
        ax.set_title(label,fontsize=12)
        ax.set_xscale("log");ax.xaxis.set_minor_locator(NullLocator())
        ticks=[.03,.12,.5,2] if codec_key else [.18,.30,.67]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
        if not codec_key:
            ax.set_xlim(.14,.85)
            ys=[r[metric] for r in nine]
            ax.set_ylim(min(ys)-.009,max(ys)+.009)
            for r in nine:
                ax.annotate(f"Q{r['bits']}",(r["bpp"],r[metric]),ha="center",xytext=(0,7),textcoords="offset points",fontsize=8)
        ax.grid(True,color="#dce4ea",lw=.7);ax.set_axisbelow(True)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles[:4]+handles[5:],labels[:3]+["A3 Q3 / Q4","A2 Q8"],loc="upper center",ncol=5,frameon=False)
    fig.subplots_adjust(top=.86,wspace=.28,hspace=.37,bottom=.13)
    fig.text(.5,.035,"3 张原照 × 各 3 种风格的均值  ·  单图 bpp（对数坐标，风格已预装）",ha="center")
    fig.savefig(HERE/"other-metrics.png",dpi=170)
    plt.close(fig)

if __name__=="__main__":
    data=collect()
    codecs=baselines({r["source"] for r in data})
    summary=summarize(data,codecs)
    plot(data,codecs,summary)
    plot_other(summary,codecs,data)
    gallery(data)
