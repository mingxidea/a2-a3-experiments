"""Summarize complete measured LALIC panels and their budget coverage."""
import csv
from pathlib import Path
from statistics import fmean

OUT=Path(__file__).resolve().parent
BUDGETS=(.015,.02,.035,.055,.12,.22)

def main():
    panels=[]
    for path in sorted(OUT.glob("per-image*.csv")):
        with path.open(encoding="utf8",newline="") as f:rows=list(csv.DictReader(f))
        if len(rows)<24:
            continue
        assert len(rows)==24 and len({r["source"] for r in rows})==24,path
        bpp=[float(r["bpp"]) for r in rows]
        panels.append(dict(setting=rows[0]["setting"],file=path.name,images=24,
                           mean_bpp=fmean(bpp),mean_payload_bpp=fmean(float(r["bpp_payload"]) for r in rows),
                           min_bpp=min(bpp),max_bpp=max(bpp),mean_psnr_rgb8=fmean(float(r["psnr_db"]) for r in rows),
                           mean_psnr_float=fmean(float(r["psnr_float"]) for r in rows),
                           overhead_bytes=int(rows[0]["container_overhead"]),
                           **{f"n_le_{x:g}":sum(v<=x for v in bpp) for x in BUDGETS}))
    with (OUT/"summary.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(panels[0]));writer.writeheader();writer.writerows(panels)
    native=next(x for x in panels if x["setting"]=="q1-native")
    lines=["# LALIC（RWKV）Kodak24 实码流对照","",
           "采用作者公开的 MSE 权重，对 Kodak24 24 张原图运行 LALIC 的实际 rANS 编解码。"
           "原生档与固定 BICUBIC 外部缩放档分别报告。评价使用原图尺寸，包内记录原图及内部尺寸。",
           "",
           "| 设置 | 原图数 | 完整包 bpp 均值 | bpp 范围 | RGB8 PSNR 均值 | ≤0.015 | ≤0.020 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a in panels:
        lines.append(f"| [{a['setting']}]({a['file']}) | {a['images']} | {a['mean_bpp']:.6f} | "
                     f"[{a['min_bpp']:.6f}, {a['max_bpp']:.6f}] | {a['mean_psnr_rgb8']:.3f} dB | "
                     f"{a['n_le_0.015']}/24 | {a['n_le_0.02']}/24 |")
    lines+=["",
            f"作者原生 q1 公布的 Kodak 平均点为 0.114841 bpp / 29.255744 dB。其评测按熵流有效载荷计数。"
            f"本地 q1 原生对应有效载荷 {native['mean_payload_bpp']:.6f} bpp，浮点输出 PSNR {native['mean_psnr_float']:.6f} dB。"
            f"本次本地结果包含 {native['overhead_bytes']} B 的传输封装，每图分母为原始 W×H。"
            "CPU 翻译与官方 CUDA 二进制的逐像素及跨后端流兼容性未测试。 [作者结果](https://github.com/sjtu-medialab/RwkvCompress/blob/d2808464be304a956ff94687b1b0f2c1e68fe8dc/results/kodak-lalic.json)",
            "",
            "## 封装与复跑","",
            "作者源码固定到 d2808464，q1 权重来自仓库指向的 Drive，下载的文件名为 lalic-q1.pth。"
            "本机没有 nvcc，CPU C++ 实现跟随上游的 32 段 BiWKV4 前向递推。"
            "合成张量的独立稠密检验最大绝对差为 2.5×10⁻⁶。"
            "严格加载作者权重，其余变换、码本和码流调用沿用上游。CPU rANS 来自本地 CompressAI 1.2.8。",
            "",
            "每个 LLC1 文件包含模型档位、原始尺寸和内部尺寸、潜变量几何、11 段流的长度与 rANS 数据。"
            "逐图从磁盘码流重建各组件并解码。外部缩放先 BICUBIC 缩到指定长边，再按原算法居中补零。"
            "解码裁掉补边后，在 RGB8 上 BICUBIC 恢复原始尺寸。表中路径相对项目根。"
            "编码和解码计时包含本地作业并发影响。",
            "",
            "## MRT 备选","",
            "MRT 官方仓库已有真实码流评测入口；执行要求训练好的 Stage-2 final.pt。"
            "仓库列出的 TiTok 和 MaskGIT 权重属于训练基座。GitHub Releases 为空，仓库树及说明未找到可下载的 MRT Stage-2 权重，"
            "本轮没有 MRT 实码流点。 [官方源码](https://github.com/luke1453lh/MRT) · [论文](https://arxiv.org/abs/2511.06717)",
            "",
            "[预算汇总](summary.csv) · [码流审计](packet-audit.json) · [实际编码脚本](../../../work/weekly-1210-codecs/lalic/codec.py) · "
            "[CPU 算子](../../../work/weekly-1210-codecs/lalic/biwkv_cpu.cpp) · [官方源码及权重入口](https://github.com/sjtu-medialab/RwkvCompress)",
            ""]
    (OUT/"README.md").write_text("\n".join(lines),encoding="utf8")

if __name__=="__main__":
    main()


