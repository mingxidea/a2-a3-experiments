"""Score extra A2 metrics and build the Kodak24 analysis and local gallery."""
import json
from collections import Counter
import math
from pathlib import Path
from statistics import mean
import sys

from PIL import Image
from . import analyze as common

OUT = common.ROOT / "results/A2"
SOURCES = [f"kodim{i:02d}" for i in range(1, 25)]
FIELDS = ["psnr_db", "ssim", "ms_ssim", "topiq_fr", "liqe", "qualiclip", "qrealign", "topiq_nr",
          "csd_gain", "installed_bpp", "first_use_bpp"]


def extra():
    import torch
    import numpy as np
    from pytorch_msssim import ms_ssim
    from preference_model.omni22.new_topiq_fr import bootstrap
    from preference_model.omni22.topiq import load_network, image_tensor
    weights = common.ROOT / "work/topiq/weights"
    dest = OUT / "extra.json"
    scores = json.loads(dest.read_bytes()) if dest.exists() else {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fr, _ = bootstrap(weights / "cfanet_fr_kadid_res50-2c4cc61d.pth", "official-fr")
    nr = load_network(weights=weights / "cfanet_nr_koniq_res50-9a73138b.pth")
    fr.eval().to(device)
    nr.eval().to(device)
    def rgb(path):
        with Image.open(path) as im:
            return torch.from_numpy(np.array(im.convert("RGB"))).permute(2,0,1)[None].to(device).float()/255
    with torch.inference_mode():
        for source in SOURCES:
            paths = sorted((OUT / "outputs" / source).glob("*.png"))
            pending = [(p, common.sha(p.read_bytes())) for p in paths]
            pending = [(p,h) for p,h in pending if h not in scores]
            if not pending:
                continue
            source_path = common.INPUT / "sources" / (source+".png")
            ref, small_ref = rgb(source_path), image_tensor(source_path,192)[None].to(device)
            for p,h in pending:
                small = image_tensor(p,192)[None].to(device)
                scores[h] = dict(ms_ssim=ms_ssim(rgb(p),ref,data_range=1).item(),
                                 topiq_fr=fr(small,small_ref).item(), topiq_nr=nr(small).item())
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(scores))
            temp.replace(dest)
    print("MS-SSIM / TOPIQ", len(scores))


def summary(label, group):
    return dict(group=label, count=len(group), top1=sum(int(r["target_rank"])==1 for r in group),
                **{k:mean(float(r[k]) for r in group) for k in FIELDS})


def publish():
    common.OUT = OUT
    rows = common.read_csv(OUT/"per-image.csv")
    scores = json.loads((OUT/"extra.json").read_bytes())
    assert len(rows)==len(scores)==528
    for r in rows:
        r.update(scores[r["output_sha256"]])
        assert all(math.isfinite(float(r[k])) for k in FIELDS)
    common.write_csv("per-image.csv",rows)
    by_style=[summary(s,[r for r in rows if r["style"]==s]) for s in common.STYLES]
    by_source=[summary(s,[r for r in rows if r["source"]==s]) for s in SOURCES]
    common.write_csv("by-style.csv",by_style)
    common.write_csv("by-source.csv",by_source)
    g=summary("Kodak24",rows)
    sessions=common.read_csv(OUT/"sessions.csv")
    batch=common.read_csv(OUT/"batch-rates.csv")
    high=max(by_style,key=lambda r:r["top1"])["top1"]
    low=min(by_style,key=lambda r:r["top1"])["top1"]
    above=sum(float(r["csd_gain"])>0 for r in rows)
    lines=["# A2 · Kodak24 全量结果", "", "24 张照片 × OmniConsistency 官方 22 种风格，共 528 张。沿用三图试验并核验其中 66 张，新生成 462 张。固定种子 42、30 步、CFG 4、双向量增益 1，在原图分辨率从接收端噪声重建。", "",
           "[离线图册](index.html) · [逐图指标](per-image.csv) · [按风格](by-style.csv) · [按源图](by-source.csv) · [生成核验](verification.json)", "",
           "## 应用层实测码率","",
           f"每张源图有 393,216 个像素。每种风格独立发送时，预装风格向量的平均码率为 {g['installed_bpp']:.6f} bpp，首次同时发送双向量的平均码率为 {g['first_use_bpp']:.6f} bpp。包含内容描述、量化与校验信息、字段头和风格编号。双方共享基础模型、接收参数与风格描述。", "",
           "同一源图请求全部 22 种风格，只传一次内容包。以每张输出的像素数摊销，预装和首次发送风格库的平均值分别为 "+ " / ".join(f"{mean(float(r[k+'_22_bpp_per_output']) for r in sessions):.6f}" for k in ("installed","first_use"))+" bpp。", "",
           "同一接收端连续处理全部 24 张源图，按 528 张输出的总像素数摊销：", "",
           "| 初始风格库 | 总字节 | bpp/输出像素 |","|---|---:|---:|"]
    for r in batch:
        lines.append(f"| {r['starting_bank']} | {r['bytes']} | {float(r['bpp_per_output_pixel']):.6f} |")
    lines+=["","## 质量与风格","", "全参考指标使用同一张 Kodak 原图，衡量风格化后的内容和外观保真。PSNR、SSIM、MS-SSIM 使用原尺寸 RGB，TOPIQ-FR 使用 KADID 权重，TOPIQ-NR 使用 KonIQ 权重，两者沿用项目 192 × 192 输入。无参考分数描述技术画质。", "",
            "| 指标 | 528 张均值 |","|---|---:|"]
    for k in FIELDS[:8]:
        lines.append(f"| {k} | {g[k]:.4f} |")
    lines+=["", f"冻结 CSD 风格中心判断中，{g['top1']}/528 张的最近类别为目标，{above}/528 张比原图更接近目标中心。平均目标余弦增量 {g['csd_gain']:.4f}。", "",
            f"命中最多（{high}/24）："+", ".join(r["group"] for r in by_style if r["top1"]==high)+"。命中最少（"+str(low)+"/24）："+", ".join(r["group"] for r in by_style if r["top1"]==low)+"。",
            "", "每张源图只有一个种子。上述统计描述该固定配置下的 Kodak24，22 个风格结果共享同一源图。"]
    confusion=Counter(r["predicted_style"] for r in rows if r["style"]=="Paper_Cutting")
    lowest=min(by_style,key=lambda r:r["ssim"])
    highest=max(by_style,key=lambda r:r["ssim"])
    lines += ["", "## 风格命中与原图保真的关系", "",
              f"在 24 张 Paper_Cutting 输出中，{confusion['Vector']} 张的最近中心为 Vector，"
              f"{confusion['Origami']} 张为 Origami。这说明在当前 CSD 表征下，剪纸输出容易与矢量画和折纸混淆。",
              "", f"按风格平均，{lowest['group']} 的原图 SSIM 最低（{lowest['ssim']:.4f}），"
              f"其目标风格命中 {lowest['top1']}/24；{highest['group']} 的原图 SSIM 最高（{highest['ssim']:.4f}），"
              f"命中 {highest['top1']}/24。保留原图像素结构与形成可辨认的目标风格，可以给出不同的排序。"]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    options="".join(f"<option>{s}</option>" for s in SOURCES)
    data=json.dumps(rows)
    html="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>A2 · Kodak24</title><style>body{font:16px/1.6 system-ui;background:#f6f6f1;color:#183c34;margin:2vw}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}figure{margin:0;background:white;padding:8px}img{width:100%;height:195px;object-fit:contain}a{color:#156658}select{font:inherit}small{display:block}</style><h1>A2 · Kodak24</h1><p>24 张源图 × 22 种风格 · 点击图片查看原尺寸</p><label>源图 <select id=s>OPTIONS</select></label> · <a href="report.md">报告</a> · <a href="per-image.csv">逐图指标</a><p>单张请求码率依次为预装风格向量和首次发送双向量。</p><section id=grid></section><script>const rows=DATA;function card(path,label,detail){const f=document.createElement('figure'),a=document.createElement('a'),i=new Image(),c=document.createElement('figcaption'),v=document.createElement('small');a.href=i.src=path;i.alt=c.textContent=label;v.textContent=detail;a.append(i);f.append(a,c,v);grid.append(f)}function show(){grid.replaceChildren();card('../../experiments/kodak_style_routes/full24/input/sources/'+s.value+'.png','Kodak 原图','');for(const r of rows.filter(r=>r.source===s.value)){card('outputs/'+r.source+'/'+r.style+'.png',r.style,Number(r.installed_bpp).toFixed(5)+' / '+Number(r.first_use_bpp).toFixed(5)+' bpp · 风格名次 '+r.target_rank+'/22')}}s.onchange=show;show()</script></html>"""
    (OUT/"index.html").write_text(html.replace("OPTIONS",options).replace("DATA",data),encoding="utf-8")


if __name__=="__main__":
    if sys.argv[1]=="extra":
        extra()
    else:
        publish()
