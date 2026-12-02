"""Matched-source rate-quality figures and measured operating-point summaries."""
from collections import defaultdict
import json
from statistics import mean
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FuncFormatter,NullLocator
from PIL import Image,ImageDraw,ImageFont
from evaluate import ROOT,A3,HERE,read,dump,sha

SOURCES=("kodim03","kodim13","kodim23")
STYLES=("3D_Chibi","Pixel","Pop_Art","Paper_Cutting")
NAMES={"vtm_yuv444":"VTM 4:4:4","mbt2018":"mbt2018","cheng2020-anchor":"cheng2020-anchor"}
METRICS=("bpp","first_use_bpp","liqe","qualiclip","qrealign","clip_i","lpips","csd","psnr_db","ssim")

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["phase"],r["tag"]].append(r)
    return [dict(phase=p,tag=k,n=len(g),**{m:mean(float(r[m]) for r in g) for m in METRICS},
                 top1=sum(int(r["target_rank"])==1 for r in g)) for (p,k),g in groups.items()]

def write_report(p0,points,p2,raw):
    columns=("bpp","first_use_bpp","liqe","qrealign","csd","clip_i","lpips")
    def table(items):
        header=["| 档位 | 预装 bpp | 首次 bpp | LIQE ↑ | Q-ReAlign ↑ | CSD ↑ | CLIP-I ↑ | LPIPS ↓ | Top-1 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        return header+["| "+r["tag"]+" | "+" | ".join(f"{r[k]:.4f}" for k in columns)
                       +f" | {r['top1']}/{r['n']} |" for r in items]
    expanded={r["tag"]:r for r in summarize(p0)}
    lines=["# A3 单图内容向量压缩实验","",
           "每个风格化请求独立计费。预装口径以实际内容帧加 6 B 风格请求计；首次口径再计入该风格实际封包。"
           "所有点均由接收端解码码流并生成 PNG。原照作为 CLIP-I、LPIPS、PSNR 和 SSIM 的参考。","",
           "## 扩展后的 19 对 PTQ 样本","",
           "原 10 对与指定 3 × 4 的并集覆盖 5 张原照。每对等权，因此不同原照的权重随入选风格数变化。",""]
    lines+=table([expanded[tag] for tag in ("Q8","Q4","Q3","T075","Q2")])
    lines+=["","## 固定 3 张原照 × 4 种风格","",
            "kodim03、kodim13、kodim23 各评 Pixel、3D_Chibi、Pop_Art、Paper_Cutting；每行包含 12 张输出。",""]
    lines+=table(sorted(points,key=lambda r:(r["phase"],r["bpp"])))
    lines+=["","![A3 与原照编码器的同源对比](rate-quality-003-030.png)","",
            "## 接近 0.05 bpp 的真实档位","",
            "下表按每张源照片选取与 0.05 bpp 距离最小的可用档位。传统编码器直接传送原照；A3 同时生成目标风格。"
            "数值为实测点，部分传统编码器的最低档也高于 0.05。","",
            "| 原照 | 方法 | 实际档位 | bpp | LIQE | Q-ReAlign |","|---|---|---|---:|---:|---:|"]
    for src in ("kodim13","kodim23"):
        groups=[("A3 RD · Pixel",[r for r in p2 if r["source"]==src and r["style"]=="Pixel"])]
        groups += [(name,[r for r in raw if r["source"]==src and r["codec"]==codec]) for codec,name in NAMES.items()]
        for method,items in groups:
            best=min(items,key=lambda r:abs(float(r["bpp"])-.05))
            lines.append(f"| {src} | {method} | {best.get('tag',best.get('setting'))} | "
                         f"{float(best['bpp']):.4f} | {float(best['liqe']):.3f} | {float(best['qrealign']):.4f} |")
    lines+=["","![低码率对照](kodim23-kodim13-near005.jpg)","",
           "8,192 维 RD 以单图 200 步 Stage 1 的 FP32 向量为起点。每个 λ 联合优化内容、步长及熵模型，"
           "同时使用与该档预算对应的初始 scale。各阶段的逐图结果、来源和校验细节见同目录 CSV、provenance.md 和 verification.log。"]
    (A3/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")

def main():
    p0=read(A3/"a3-points.csv")
    p1=read(A3/"phase1_dim_scan_summary.csv")
    p2=read(A3/"phase2_rd_curve.csv")
    subset=[r for r in p0+p1+p2 if r["source"] in SOURCES and r["style"] in STYLES]
    pts=summarize(subset)
    assert all(p["n"]==12 for p in pts)
    dump(A3/"fixed12-summary.csv",pts)
    dump(A3/"phase0-expanded-summary.csv",summarize(p0))
    pack=ROOT/"deliverables/Kodak24原照全量报告"
    assets={r["original_path"]:pack/r["package_path"] for r in read(pack/"data/asset-index.csv")}
    raw=[r for r in read(pack/"report/measurements.csv") if r["track"]=="A" and r["source"] in SOURCES]
    for r in raw:
        assert sha(assets[r["decoded_path"]])==r["sha256"] and sha(assets[r["bitstream_path"]])==r["bitstream_sha256"]
        assert abs(8*assets[r["bitstream_path"]].stat().st_size/(int(r["width"])*int(r["height"]))-float(r["bpp"]))<1e-9
    plt.rcParams.update({"font.family":"Microsoft YaHei","pdf.fonttype":42,"axes.spines.right":False,
                        "axes.spines.top":False,"axes.labelcolor":"#18344b","font.size":10})
    fig,axes=plt.subplots(2,1,figsize=(8.5,7.8),sharex=True)
    groups=defaultdict(list)
    for r in raw:
        groups[r["codec"],r["setting"]].append(r)
    for ax,m,title in zip(axes,("liqe","qrealign"),("LIQE（1–5）","Q-ReAlign（0–1）")):
        for method,color,marker in zip(NAMES,("#2561cb","#147e74","#7854ba"),("o","s","^")):
            values=sorted((mean(float(v["bpp"]) for v in g),mean(float(v[m]) for v in g))
                          for (c,_),g in groups.items() if c==method)
            ax.plot(*zip(*values),color=color,marker=marker,ms=4,label=NAMES[method])
        for p,label,color,marker in (("phase2","A3 RD","#bc2f3b","*"),
                ("8192","降维 8192","#d57b19","D"),("4096","降维 4096","#875527","d"),
                ("phase0","32768 维 PTQ","#546675","X")):
            series=[r for r in pts if (r["phase"]==p or (p.isdigit() and r["phase"]=="phase1"
                     and r["tag"].startswith("K"+p+"-")))]
            series=sorted(series,key=lambda v:v["bpp"])
            ax.plot([r["bpp"] for r in series],[r[m] for r in series],color=color,marker=marker,
               ms=10 if p=="phase2" else 6,ls="-" if p=="phase2" else ":",lw=1.6,label=label)
        # Keep a small left margin for the measured low endpoint just below 0.03.
        low=min(r["bpp"] for r in pts if r["phase"]=="phase2")
        ax.set_xscale("log");ax.set_xlim(min(.03,low*.97),.30)
        if m=="liqe":
            for r in pts:
                if r["phase"]=="phase2":
                    weight=next(v["lambda_rate"] for v in p2 if v["tag"]==r["tag"])
                    ax.annotate(f"λ={float(weight):g}",(r["bpp"],r[m]),xytext=(2,10),
                                ha="left",textcoords="offset points",fontsize=8,color="#932332")
        ax.xaxis.set_major_locator(FixedLocator([.03,.04,.05,.075,.10,.16,.20,.30]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"));ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylabel(title);ax.grid(color="#dce4eb",lw=.7);ax.set_axisbelow(True)
    axes[-1].set_xlabel("单图单风格 bpp（风格已预装，对数坐标）")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.994),ncol=4,frameon=False)
    fig.subplots_adjust(top=.86,bottom=.13,hspace=.17,left=.10,right=.965)
    fig.text(.10,.035,"A3 为 3 张照片 × 4 个目标风格的均值。传统编码器为相同 3 张原照直接编码的均值。",fontsize=9)
    fig.savefig(A3/"rate-quality-003-030.png",dpi=180)
    fig.savefig(A3/"rate-quality-003-030.pdf")
    plt.close(fig)
    panels=[]
    for src in ("kodim23","kodim13"):
        original=ROOT/f"experiments/kodak_style_routes/full24/input/sources/{src}.png"
        entries=[("Kodak",original,None)]
        q8=next(r for r in p0 if r["source"]==src and r["style"]=="Pixel" and r["tag"]=="Q8")
        entries.append(("A2 Q8  Pixel",ROOT/q8["image"],float(q8["bpp"])))
        for tag,label in (("K4096-Q4","4K Q4"),("K8192-Q3","8K Q3")):
            r=next(r for r in p1 if r["source"]==src and r["style"]=="Pixel" and r["tag"]==tag)
            entries.append(("A3 "+label+"  Pixel",ROOT/r["image"],float(r["bpp"])))
        selected_rd={}
        for sty in ("Pixel","Paper_Cutting"):
            r=min((r for r in p2 if r["source"]==src and r["style"]==sty),key=lambda r:abs(float(r["bpp"])-.05))
            selected_rd[sty]=("A3 RD  "+sty,ROOT/r["image"],float(r["bpp"]))
        entries.append(selected_rd["Pixel"])
        for codec in NAMES:
            r=min((r for r in raw if r["source"]==src and r["codec"]==codec),key=lambda r:abs(float(r["bpp"])-.05))
            entries.append((NAMES[codec],assets[r["decoded_path"]],float(r["bpp"])))
        q2=next(r for r in p0 if r["source"]==src and r["style"]=="Pixel" and r["tag"]=="Q2")
        entries.append(("A3 Q2  Pixel",ROOT/q2["image"],float(q2["bpp"])))
        entries.append(selected_rd["Paper_Cutting"])
        panels.append((src,entries))
    canvas=Image.new("RGB",(5*465,2*2*359+64),"white")
    draw=ImageDraw.Draw(canvas);font=ImageFont.truetype("arialbd.ttf",19)
    for i,(src,entries) in enumerate(panels):
        offset=i*(2*359+32);draw.text((6,offset+3),src,font=font,fill="#132f44")
        for j,(label,path,bpp) in enumerate(entries):
            x=j%5*465;y=offset+32+j//5*359
            with Image.open(path) as im:
                im.thumbnail((458,306),Image.Resampling.LANCZOS)
                canvas.paste(im,(x,y))
            draw.text((x+4,y+309),label+("   %.4f bpp"%bpp if bpp is not None else ""),font=font,fill="#132f44")
    canvas.save(A3/"kodim23-kodim13-near005.jpg",quality=94)
    write_report(p0,pts,p2,raw)

if __name__=="__main__":
    main()
