"""Regenerate the measured tables used in the weekly report."""
import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent
ORDER = ("A3-installed","AEIC-SE","RDEIC","MS-ILLM","LALIC","LIC-TCM",
         "vtm_yuv444","mbt2018","cheng2020-anchor")
DISPLAY = {"A3-installed":"A3（已安装）","vtm_yuv444":"VTM 24.0 4:4:4",
           "mbt2018":"MBT2018","cheng2020-anchor":"Cheng2020 Anchor"}


def read(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def fmt(row,key,precision):
    return f"{float(row[key]):.{precision}f}" if row.get(key) else "—"


def main():
    budgets=read("strict-budget.csv")
    pairs=read("strict-budget-paired.csv")
    nearby=read("near-rate-coverage.csv")
    families={row["codec"] for row in nearby}
    text=["# Kodak24 实测对照表","",
          "每个入表设置覆盖同一组 24 张图。预算要求每个文件都达标，同一方法的全部合格设置中，以 DINOv2-Spatial 均值最高的一档为代表。破折号表示缺少同口径数值；全档数据及区间见 [固定设置](fixed-settings.csv)。",""]
    for cap in (.015,.020):
        text += [f"## 单图硬上限 {cap:.3f} bpp","",
                 "| 方法 | 入选固定设置 | 平均 bpp | 最大 bpp | PSNR ↑ | DINO ↑ | LPIPS ↓ |",
                 "|---|---|---:|---:|---:|---:|---:|"]
        for family in ORDER:
            item=next((r for r in budgets if r["codec"]==family and float(r["budget"])==cap),None)
            if item is None:
                continue
            name=DISPLAY.get(family,family)
            if not item["setting"]:
                text.append(f"| {name} | 当前无合格已评分设置 | — | — | — | — | — |")
                continue
            fields=[name,item["setting"]]+[fmt(item,k,n) for k,n in (
                ("mean_bpp",5),("max_bpp",5),("psnr_db",2),("dino_mix",4),("lpips",4))]
            text.append("| "+" | ".join(fields)+" |")
        text.append("")
    text += ["## 同一预算选出的配置与 A3 的配对差值","",
             "DINO 差值取原照重建方法减去 A3。同一图源的十个 A3 风格先取均值，再以图源为单位重采样 4,000 次。区间为描述性百分位区间，条件是已选定配置。","",
             "| 硬上限 | 方法 | 平均实际 bpp 差 | DINO 差 | 配对 95% 区间 |",
             "|---:|---|---:|---:|---|"]
    for r in pairs:
        if float(r["budget"]) in (.015,.020):
            text.append(f"| {float(r['budget']):.3f} | {r['codec']} | {float(r['bpp']):+.5f} | {float(r['dino_mix']):+.4f} | [{fmt(r,'dino_mix_lo',4)}, {fmt(r,'dino_mix_hi',4)}] |")
    text += ["","## 同源实测速率接近的覆盖数","",
             "每个方法对每张图只按码率选离 A3 最近的真实配置。大码率除以小码率不超过 1.05 才入组。表内分母均为 24，仅对覆盖到的图源计算差值。[逐图配对](near-rate-pairs.csv) · [覆盖与指标差值](near-rate-coverage.csv)","",
             "| 方法 | R005 | R010 | R015 | R020 |","|---|---:|---:|---:|---:|"]
    for family in sorted(families):
        counts={r["tag"]:r["matched"] for r in nearby if r["codec"]==family}
        text.append("| "+" | ".join([family]+[counts.get(tag,"—")+"/24" for tag in ("R005","R010","R015","R020")])+" |")
    (OUT/"tables.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
