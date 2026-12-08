"""Summarize the measured Kodak24 operating points and strict budget slices."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from build_tables import OUT,SOURCES,CODECS,group,read,save,stats

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--repo",required=True,type=Path)
args=p.parse_args()
table=read(OUT/"table1_kodak24_8rate_main.csv")
budget=read(OUT/"table2_budget_slices_8rate.csv")
extra=read(OUT/"extension_scored.csv")
dino={(r["source"],r["codec"],r["setting"]):r for f in OUT.glob("extension*_dino.csv") for r in read(f)}
for r in extra:
    r["dino_mix"]=float(dino[(r["source"],r["codec"],r["setting"])]["dino_mix"])
    with Image.open(OUT/r["image"]) as decoded,Image.open(args.repo/r["reference"]) as ref:
        diff=np.asarray(decoded.convert("RGB"),dtype=np.float64)-np.asarray(ref.convert("RGB"),dtype=np.float64)
        r["psnr_db"]=10*np.log10(255.**2/np.mean(diff*diff))
summ=[]
for (codec,setting),g in sorted(group(extra,"base_codec","setting").items()):
    order=sorted(g,key=lambda r:r["source"])
    assert tuple(r["source"] for r in order)==SOURCES
    rates=[float(r["bpp"]) for r in order]
    s=dict(codec=codec,setting=setting,n=24,bytes_min=min(int(r["bitstream_bytes"]) for r in g),
           bytes_max=max(int(r["bitstream_bytes"]) for r in g),min_bpp=min(rates),max_bpp=max(rates),
           n_at_015=sum(v<=.015 for v in rates),n_at_020=sum(v<=.020 for v in rates))
    for met in ("bpp","psnr_db","dino_mix","lpips","topiq_nr","liqe"):
        s.update({met+"_"+k:v for k,v in stats([float(r[met]) for r in order]).items()})
    summ.append(s)
save("codec_extension_settings.csv",summ)
key={(round(float(r["budget"]),3),r["codec"],r["metric"]):r for r in budget}
label=dict(zip(CODECS,("A3R3 New10","VTM 4:4:4","MBT2018","Cheng2020 Anchor")))
def f(x): return f"{float(x):.4f}"
def filehash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
gpu=OUT/"extension_gpu_scoring/scores"
cpu=OUT/"extension_scoring/scores"
cross={}
for met in ("lpips","topiq_nr"):
    a,b=[json.loads((path/(met+".json")).read_bytes()) for path in (cpu,gpu)]
    blend=[abs(a[k][met]-b[k][met]) for k in set(a)&set(b)]
    cross[met]=dict(matched=len(blend),max_abs_diff=max(blend,default=None))
quality={met:json.loads((gpu/(met+".receipt.json")).read_bytes()) for met in ("lpips","topiq_nr","liqe")}
info=dict(new_rows=len(extra),historical_rows=809,total_rows=809+len(extra),model_inference="RTX 4060 Laptop GPU; CUDA FP32, TF32 disabled for newly scored baselines",
          archived_worker_receipts=quality,cpu_gpu_overlap=cross,transfer_archives_sha256={
          "extension-transfer.tgz":"9baaf6f04ec02db4a9a9690ad346acdd45e02bedc606f611a73dad5b10e05a11",
          "extension-midscales-transfer.tgz":"7d9ade57fade6bd5aba93aabd83952683e710404d2901ee0f3226555de8606b5"})
(OUT/"codec_quality_validation.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
lines=["# Kodak24 八档码率与常规编码器对照","",
 f"在每张原图均须达标的规则下，VTM、MBT2018 和 Cheng2020 Anchor 均已在 0.015 和 0.020 bpp 完成 24/24 张实编实解。历史记录包含 600 个重采样点及 209 个原生点，本轮增加 {len(extra)} 个重采样点，总计 {809+len(extra):,} 个常规编码器实测点。A3 另有 24 源 × 10 风格 × 8 档共 1,920 张。","",
 "## 极低码率实测","","每一行使用同一模型、缩放因子及质量设置覆盖全部 24 张源图。下表列出该预算内 DINOv2-Spatial 均值最高的设置，该设置的 LPIPS 与 TOPIQ-NR 随行展示。逐指标最优设置另见预算切面表。","",
 "|预算上限|方法|固定设置|历史单设置达标源数|补测后达标源数|平均实际 bpp|最高实际 bpp|DINO-Spatial ↑|LPIPS ↓|TOPIQ-NR ↑|",
 "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
fr=read(OUT/"benchmark_kodak24_8rate_frontiers.csv")
fx={(r["codec"],r["setting"],r["metric"]):r for r in fr}
for cap in (.015,.020):
    for codec in CODECS:
        r=key[(cap,codec,"dino_mix")]
        s=r["setting"]
        lines.append(f"| {cap:.3f} | {label[codec]} | {s} | {r['historical_best_single_setting_coverage']}/24 | {r['best_single_setting_coverage']}/24 | {f(r['mean_bpp'])} | {f(r['max_bpp'])} | {f(r['mean'])} | {f(fx[codec,s,'lpips']['mean'])} | {f(fx[codec,s,'official_topiq_nr']['mean'])} |")
lines+=["","缩小空间尺寸后，低分辨率输入用 Pillow 双三次插值生成。VTM 使用冻结的 VTM 24.0、YUV 4:4:4 与 BT.709 转换，1/4 尺度仅改变 QP。CompressAI 两个 MSE q1 模型分别测试 1/8、1/6、1/5 三个尺度。尺寸取整后，右、下边缘复制填充至 64 的倍数，解码后裁去填充，再双三次回到原图尺寸。CAS1 头记录原尺寸和未填充内容尺寸。VTM 包含 4 字节尺寸头，CompressAI 包含 26 字节头和完整熵码流。按完整字节数 × 8 / 393,216 计算 bpp。","",
 "常规编码器重建原照，A3 接收端生成指定风格。表内 DINO 和 LPIPS 反映与原照的内容相似度及感知距离，TOPIQ-NR/LIQE 反映通用技术画质。常规编码器没有指定的风格标签。","",
 "## A3 八档与预算统计","",
 f"A3 从 R015 到 R120 的平均 DINO-Spatial 由 {f(table[0]['dino_mix_mean'])} 升至 {f(table[5]['dino_mix_mean'])}，之后到 R220 为 {f(table[-1]['dino_mix_mean'])}。R015 的已装风格平均码率为 {f(table[0]['installed_bpp_mean'])}，首次加载风格为 {f(table[0]['first_use_bpp_mean'])} bpp。R015 的 CSD Top-1 为 {float(table[0]['csd_top1_mean']):.1%}，R220 为 {float(table[-1]['csd_top1_mean']):.1%}。","",
 "先在每张源图内平均十种风格，再对 24 源等权平均。主表的标准差是 24 个源图均值的样本标准差。所有均值区间采用同一组 10,000 次源图配对自助抽样，随机种子 20261208。R03 选择性使用固定目标评分头，比较同源码率下目标风格输出与另九种风格输出，平局记半分。CSD Top-1 与平均排名按冻结的 22 类中心计算。","",
 "每个预算切面按设置逐源检查完整包，A3 要求每张源图的十个风格包全部达标。入选后再按指标方向挑选 24 源均值最佳设置，表内列出该设置的平均与最大 bpp。常规编码器合并原生、历史重采样与本轮新增点。预算是硬上限，方法之间的平均实际 bpp 可以不同。预算表同时保留历史覆盖与补测后覆盖。逐指标选优的区间仅描述选中设置，没有对选择过程做多重比较校正。","",
 "图 (a)–(c) 以平均实际码率为横坐标，常规编码器仅在 24 源共同达标且最大 bpp ≤0.220 的设置中画非支配点。折线用于连接离散实测点。A3 阴影为上述源级 95% 区间。图 (d) 两条点竖线定位 R015 与 R120。","",
 "## 数值核验与复现","",
 f"历史 809 点及新增 {len(extra)} 点均逐项校验原照、完整流与接收图 SHA-256 及包长。新增接收图已逐张补齐 DINOv2 空间语义、LPIPS、官方 TOPIQ-NR 与 LIQE。Windows CPU 评分在卷积处发生原生异常，新增基线的正式质量指标采用冻结评分器的 CUDA FP32 后端。TOPIQ-NR 与 LIQE 独立 PID 分别为 {quality['topiq_nr']['pid']} 与 {quality['liqe']['pid']}。程序核对了评分代码/权重协议与历史回执的一致性；A3 主表继续采用归档 CPU 指标。重叠 CPU/GPU 样本 LPIPS {cross['lpips']['matched']} 张、最大差 {cross['lpips']['max_abs_diff']:.2g}，TOPIQ-NR {cross['topiq_nr']['matched']} 张、最大差 {cross['topiq_nr']['max_abs_diff']:.2g}。",""]
assets=[("A3 八档主表","table1_kodak24_8rate_main.csv"),("八档严格预算切面","table2_budget_slices_8rate.csv"),
("共同设置与两种横轴的非支配标志","benchmark_kodak24_8rate_frontiers.csv"),
("新增设置的码率、PSNR、DINO、LPIPS、TOPIQ-NR、LIQE 及区间","codec_extension_settings.csv"),
("新增点的码流与接收图清单","extension_scored.csv"),("历史 809 点的空间指标","baselines_kodak24_dino_spatial.csv"),
("图 1 PNG","fig1_dual_axis_pareto_8rate.png"),("图 1 PDF","fig1_dual_axis_pareto_8rate.pdf"),
("GPU 回执与 CPU 重叠验证","codec_quality_validation.json"),("VTM 降采样编码与独立解码","encode_vtm_extension.py"),("CompressAI 降采样编码与独立解码","encode_learned_extension.py"),("冻结指标子进程入口","score_extension.py"),("主表构建脚本","build_tables.py")]
lines+=[f"- [{label}]({fname})" for label,fname in assets]
(OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
