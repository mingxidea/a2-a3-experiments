"""Publish the verified 3 × 22 matrix as an offline gallery and per-source contact sheets."""
from html import escape
import json
import shutil
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from .analyze import INPUT, OUT, PIXELS, SOURCES, STYLES, read_csv, sha


def copy_verified(item, destination):
    path = INPUT / item["path"]
    assert sha(path.read_bytes()) == item["sha256"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, destination)


def contact_sheet(source):
    width, height = 270, 180
    sheet = Image.new("RGB", (width * 4, (height + 30) * 6), "#f0eee9")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    items = [("Kodak original", OUT / "sources" / f"{source}.png")]
    items += [(s, OUT / "outputs" / source / f"{s}.png") for s in STYLES]
    for i, (style, path) in enumerate(items):
        x, y = i % 4 * width, i // 4 * (height + 30)
        with Image.open(path) as im:
            sheet.paste(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 8, y + height + 5), style, fill="#202424", font=font)
    sheet.save(OUT / f"{source}-22.jpg", quality=91, subsampling=0)


def pic(path, label):
    return f'<a href="{path}"><img loading="lazy" src="{path}" alt="{escape(label)}"></a>'


def publish():
    rows = read_csv(OUT / "per-image.csv")
    keyed = {(r["source"], r["style"]): r for r in rows}
    manifest = json.loads((INPUT / "manifest.json").read_bytes())
    heads = ['<th scope="col">风格库拟合示例</th>']
    originals = ["<td>三张 Kodak 原图</td>"]
    for r in manifest["sources"]:
        if r["id"] not in SOURCES:
            continue
        source = r["id"]
        path = f"sources/{source}.png"
        copy_verified(r, OUT / path)
        heads.append(f'<th scope="col">{source} · <a href="{source}-22.jpg">22 风格拼图</a></th>')
        originals.append(f'<td>{pic(path, source + " 原图")}</td>')
        contact_sheet(source)
    examples = {s["id"]: s["refs"][0] for s in manifest["styles"]}
    body = []
    for style in STYLES:
        path = f"examples/{style}.png"
        copy_verified(examples[style], OUT / path)
        cells = [f'<th scope="row"><h2>{style}</h2>{pic(path, "拟合示例 " + style)}</th>']
        for source in SOURCES:
            row = keyed[source, style]
            png = f"outputs/{source}/{style}.png"
            warm = float(row["installed_bpp"])
            cold = float(row["first_use_bpp"])
            folder = f"streams/{source}/{style}"
            lines = [
                f'码率 <a href="{folder}.installed.bin">{warm:.5f}</a> / <a href="{folder}.first-use.bin">{cold:.5f}</a> bpp',
                f'目标风格排第 {row["target_rank"]} / 22 · 最近风格 {row["predicted_style"]}',
            ]
            more = [
                ("目标风格 CSD", "csd"), ("原图 PSNR (dB)", "psnr_db"), ("原图 SSIM", "ssim"),
                ("LIQE", "liqe"), ("QualiCLIP", "qualiclip"), ("Q-ReAlign 0.8B", "qrealign"),
            ]
            values = "".join(f'<li>{label} {float(row[key]):.4f}</li>' for label, key in more)
            cells.append(f'<td>{pic(png, source + " " + style)}<p>{"<br>".join(lines)}</p>'
                         f'<details><summary>画质与生成记录</summary><ul>{values}</ul>'
                         f'<a href="{png[:-4]}.json">接收端记录</a></details></td>')
        body.append(f'<tr data-style="{style}">{"".join(cells)}</tr>')
    options = "".join(f'<option>{s}</option>' for s in STYLES)
    doc = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kodak · VAA 双向量风格重建</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#faf9f5;color:#1c302d;font:16px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}}main{{max-width:1640px;margin:auto;padding:24px clamp(12px,4vw,58px)}}h1{{font-size:clamp(27px,4vw,50px);font-weight:600;margin:4px 0 12px;letter-spacing:-.04em}}p{{margin:6px 0}}a{{color:#186353;text-underline-offset:3px}}nav{{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin:20px 0}}select{{font:inherit;padding:5px 12px;border:1px solid #9baba4;border-radius:6px;background:white}}.table{{overflow:auto}}table{{width:100%;min-width:820px;border-collapse:collapse;table-layout:fixed}}th,td{{vertical-align:top;text-align:left;padding:10px 6px 18px}}thead th{{background:#dfe8df;padding:9px}}thead th:first-child{{width:17%}}tbody th,tbody td{{border-top:1px solid #cbd2cc}}h2{{font-size:16px;margin:0 0 5px;overflow-wrap:anywhere}}img{{width:100%;height:auto;display:block}}tbody td p,details{{font-size:13px}}summary{{cursor:pointer}}ul{{padding-left:18px}}thead td{{vertical-align:middle;font-size:14px}}[hidden]{{display:none}}
</style><main><h1>Kodak 双向量风格重建</h1><p>3 张源图 × 22 种 OmniConsistency 风格，输出 768 × 512。点击图像可查看原尺寸。</p>
<p>每格先列风格向量已预装时的码率，再列首次发送该风格向量时的码率。点击码率可读取实测码流。</p>
<nav><label>显示风格 <select id="style"><option value="">全部 22 种</option>{options}</select></label>
<a href="per-image.csv">逐图数据</a><a href="sessions.csv">22 风格累计码率</a><a href="report.md">实验报告</a></nav>
<div class="table"><table><thead><tr>{"".join(heads)}</tr><tr>{"".join(originals)}</tr></thead><tbody>{"".join(body)}</tbody></table></div></main>
<script>const sel=document.querySelector('#style');sel.onchange=()=>document.querySelectorAll('tr[data-style]').forEach(r=>r.hidden=Boolean(sel.value)&&sel.value!==r.dataset.style)</script></html>'''
    (OUT / "index.html").write_text(doc, encoding="utf-8")


def report():
    rows = read_csv(OUT / "per-image.csv")
    sessions = read_csv(OUT / "sessions.csv")
    batch = read_csv(OUT / "batch-rates.csv")
    def avg(group, field):
        return mean(float(r[field]) for r in group)
    def hits(group):
        return sum(int(r["target_rank"]) == 1 for r in group)
    lines = [
        "# Kodak 三图 × OmniConsistency 22 风格",
        "",
        "共 66 张接收端输出，每种组合生成一次。[打开完整图册](index.html) · [逐图评价和码率](per-image.csv) · [累计码率](sessions.csv)",
        "",
        "## 方法",
        "",
        "三张图分别覆盖重复物体（kodim03 帽子）、复杂自然纹理（kodim13 山林溪流）、两个可辨认主体（kodim23 鹦鹉）。"
        "22 个目标逐项对应 [OmniConsistency 官方 splits](https://huggingface.co/datasets/showlab/OmniConsistency/blob/main/README.md#included-styles-22)。"
        "每种风格使用项目已有的英文描述与学习得到的风格向量。图册第一列展示项目拟合风格库时使用的一张其他内容的示例。",
        "",
        "发送端以 Kodak 原图经 VAE 得到的潜变量作为内容拟合目标。本次复用已完成 200 步拟合的 Q8 内容向量（32768 维、rank 1），以及跨图复用的 Q8 风格向量（4096 维、rank 4）。"
        "接收端把两个向量各自投影为 240 个注意力线性层的低秩更新，逐层相加。内容增益和风格增益都取 1。"
        "Qwen 图像采样器以 seed 42 在接收端初始化噪声，从噪声执行 30 步、CFG 4 的去噪，再经 VAE 解码。"
        "原图及其空间潜变量仅在发送端使用。正向条件为共享风格描述加内容包内的源图描述，负向条件为空文本、共享基础模型。三图使用相同设置。",
        "",
        "## 应用层实测码率",
        "",
        "每个字段用 1 字节类型和 4 字节长度封装。风格选择用 1 字节编号，独立请求共 6 字节。"
        "内容包已经包含量化参数、种子、分辨率、英文内容描述及校验。基础模型、风格编号表、英文风格描述和接收端配置为共享先验。"
        "首次发送风格向量的情形同样依赖这些先验。码率按落盘 .bin 字节数 × 8 / 393216 计算，属于应用层净传输量。"
        "SSH/TCP、模型部署、存档用 JSON/ZIP 与接收端生成的 PNG 均在此口径之外。",
        "",
        "| 源图 | 单张·已预装 bpp | 单张·首次发风格 bpp 范围 | 22 张累计字节 已预装 / 首次发 | 按 22 张输出像素摊销 bpp 已预装 / 首次发 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in sessions:
        costs = [float(x["first_use_bpp"]) for x in rows if x["source"] == r["source"]]
        lines.append(f'| {r["source"]} | {float(r["installed_single_bpp"]):.6f} | {min(costs):.6f}–{max(costs):.6f} | '
                     f'{r["installed_22_bytes"]} / {r["first_use_22_bytes"]} | '
                     f'{float(r["installed_22_bpp_per_output"]):.6f} / {float(r["first_use_22_bpp_per_output"]):.6f} |')
    lines.extend(["", f'单次独立请求的总体均值为 {avg(rows,"installed_bpp"):.6f} 和 {avg(rows,"first_use_bpp"):.6f} bpp。'
                  '同源 22 种风格只发一次内容包，再顺次发 22 次请求。连续切换时，已缓存内容和风格后，每多选一次为 '
                  f'6 字节，即 {48 / PIXELS:.8f} bpp。三组累计码率分别按每张源图独立建会话统计。',
                  "", "若三张源图依次发给同一接收端，风格向量可跨源复用。将三段应用码流顺次拼接并解析，"
                  f'起始已预装风格库时共 {batch[0]["bytes"]} 字节，'
                  f'空风格库起步、22 个风格向量各发一次时共 {batch[1]["bytes"]} 字节。'
                  f'按 66 张输出摊销分别为 {float(batch[0]["bpp_per_output_pixel"]):.6f} 和 '
                  f'{float(batch[1]["bpp_per_output_pixel"]):.6f} bpp。[完整会话统计](batch-rates.csv)',
                  "", "## 内容、目标风格与技术画质", "",
                  "PSNR 和 SSIM 以同尺寸 Kodak 原图为参照。CSD 计算生成图和项目冻结的 22 类风格中心的余弦相似度，"
                  "最近中心为目标类记作 Top-1。LIQE、QualiCLIP 和 Q-ReAlign-Mini-0.8B 是无参考技术画质指标；其分数不代表风格符合度。",
                  "", "| 源图 | 目标风格 Top-1 | CSD | 相对原图 CSD 增量 | 原图 PSNR (dB) | 原图 SSIM | LIQE | QualiCLIP | Q-ReAlign |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for key in [*SOURCES, "全体"]:
        group = [r for r in rows if key == "全体" or r["source"] == key]
        scores = " | ".join(f"{avg(group, k):.4f}" for k in
                            ("csd", "csd_gain", "psnr_db", "ssim", "liqe", "qualiclip", "qrealign"))
        lines.append(f"| {key} | {hits(group)}/{len(group)} | {scores} |")
    lines.extend(["", "## 看图观察", "",
                  "- [帽子 · kodim03](kodim03-22.jpg)：Pixel 呈现像素阶梯，Pop_Art 在帽子上形成网点。3D_Chibi 将部分帽子画成戴帽人偶，Ghibli 改变了帽子排列的倾斜方向。",
                  "- [山谷 · kodim13](kodim13-22.jpg)：Fabric 用缝线和布块表达树木与河流，Paper_Cutting 用色纸分层表达同一地形。Jojo 在溪流前景加入了角色，LEGO 加入了玩具人偶，均改变了原图内容。",
                  "- [鹦鹉 · kodim23](kodim23-22.jpg)：22 种输出均可辨认两只鸟，蓝黄在左、红在右。Fabric 有织物纹理，Origami 呈现折面，Pixel 呈现方格。多种风格把原图的头部近景拉远，补画了脚爪和栖木。",
                  "", "## 逐风格表现", "", "| 目标 | Top-1 命中 | 平均目标名次（共 22 类） | 平均 CSD 增量 |",
                  "|---|---:|---:|---:|"])
    for style in STYLES:
        group = [r for r in rows if r["style"] == style]
        lines.append(f'| {style} | {hits(group)}/3 | {avg(group,"target_rank"):.2f} | {avg(group,"csd_gain"):.4f} |')
    lines.extend(["", "结果来自三张固定源图、单一随机种子和一组固定适配增益。每个目标同时使用风格文本与风格向量，此设计衡量整套接收管线的输出。",
                  "", "## 复现与核验", "",
                  "在本项目的云端 VAA/Qwen 环境中运行以下命令。INPUT 为 full24/input 的发送端素材目录，RUN 为实验目录。"
                  "封包程序仅从素材目录读取向量和文本，解包生成接收端输入目录。接收端入口与封包程序均已随结果保存。",
                  "", "```bash", 'export VAA_CODE_ROOT=/root/cloud-storage/kodak-style-routes-20261127/full24_baseline',
                  'export PYTHONPATH="$VAA_CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"', 'python wire.py "$INPUT" "$RUN"',
                  'python receiver.py --input "$RUN/received" --out "$RUN/outputs" --sources kodim03 kodim13 kodim23 '
                  '--width 768 --height 512 --native-cfg --cfg 4 --sigma 1 --steps 30 '
                  '--content-gain 1 --style-gain 1 --style-text --controls none --seed 42',
                  "```", "",
                  "逐图 CSV 的 output_sha256 对应生成 PNG。每张 PNG 旁边的 JSON 记录内容及风格向量指纹、模型指纹、种子、适配层数和提示词。"])
    verification = OUT / "verification.json"
    if verification.is_file():
        v = json.loads(verification.read_bytes())
        lines.extend(["", "独立重放使用 kodim23 的 Pixel 预装风格库码包，从该包读取内容向量和风格编号，"
                      "用已安装的 Pixel 风格向量重新去噪 30 步。与首次发送双向量得到的 PNG 文件逐字节一致。"
                      f' SHA-256 为 `{v["installed_stream_png_sha256"]}`。[核验记录](verification.json)'])
    lines.append("")
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    publish()
    report()
