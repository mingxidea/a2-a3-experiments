"""Summarize paired operating points and build a reproducible pixel-detail example."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/A2-codec-demo'
fields=['bpp','psnr_db','ssim','ms_ssim','liqe','qualiclip','qrealign']

def load(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def table(rows):
    lines=['| 任务 | 预算 | 方法 | 进入 ±5% / 配对数 | bpp | PSNR dB | SSIM | MS-SSIM | LIQE | QualiCLIP | Q-ReAlign |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    labels={'photo':'原照传输','edition':'定稿传输','generation':'A2 生成','installed':'预装','first_use':'首次','bmshj2018-hyperprior':'CompressAI'}
    for r in rows:
        cells=[labels.get(r[k],r[k]) for k in ('task','budget','method')]
        cells.append(f"{r['matched']} / {r['pairs']}")
        cells.extend(f"{float(r[k]):.4f}" for k in fields)
        lines.append('| '+' | '.join(cells)+' |')
    return lines

def main():
    rows=load('measurements.csv')
    summary=load('summary.csv')
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['task'],r['budget'],r['source'],r['style']].append(r)
    joint=defaultdict(list)
    for (task,budget,s,t),g in grouped.items():
        if task=='generation' or len(g)!=2 or not all(int(r['within_5pct']) for r in g):continue
        for r in g:joint[task,budget,r['method']].append(r)
    matched=[dict(task=k[0],budget=k[1],method=k[2],pairs=len(g),sources=len({r['source'] for r in g}),matched=len(g),
                  **{f:mean(float(r[f]) for r in g) for f in fields}) for k,g in joint.items()]
    with (OUT/'both-matched.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=matched[0]);w.writeheader();w.writerows(matched)
    demo_keys={(r['source'],r['style']) for r in rows if r['task']=='edition'}
    demo_reference=[]
    for budget in ('installed','first_use'):
        matched_gen=[r for r in rows if r['task']=='generation' and r['budget']==budget and (r['source'],r['style']) in demo_keys]
        demo_reference.append(dict(task='同九格 A2 生成',budget=budget,method='A2',pairs=len(matched_gen),matched=len(matched_gen),
                                   **{f:mean(float(r[f]) for r in matched_gen) for f in fields}))
    g=grouped['edition','installed','kodim23','Pixel']
    reference=ROOT/g[0]['reference']
    canvas=Image.new('RGB',(810,301),'white'); draw=ImageDraw.Draw(canvas)
    for i,(name,path,rate) in enumerate([('A2 Pixel',reference, float(g[0]['target_bpp']))]+[(r['method'],ROOT/r['image'],float(r['bpp'])) for r in g]):
        with Image.open(path) as im:
            crop=im.crop((400,75,528,203)).resize((256,256),Image.Resampling.NEAREST)
        canvas.paste(crop,(270*i,0));draw.text((270*i+2,262),name,fill='black');draw.text((270*i+2,277),f'{rate:.4f} bpp',fill='black')
    canvas.save(OUT/'kodim23-edition-detail.png')
    text=['# A2 与 VVC、CompressAI 的实码流对照','',
    '[离线交互 demo](index.html) · [逐样本指标、参考图、码流和哈希](measurements.csv) · [汇总](summary.csv) · [共同近码率子集](both-matched.csv)','',
    '## 结果解读','',
    'A2 在 528 组单请求中平均使用 0.6752 bpp（预装）或 0.7658 bpp（首次），产生相同风格图。原照参考下 A2 的 PSNR 为 8.83 dB；同一照片直接传输时，预装预算最近档的 VVC 与 CompressAI 分别为 34.31 和 34.79 dB。后两项衡量原照保存度，A2 的分数也计入了有意的风格和构图变化。',
    '九张风格定稿在预装预算下，两种编码都进入 ±5% 的有五张。该子集上，CompressAI 使用 0.6813 bpp，平均 PSNR 38.21 dB；VVC 使用 0.6871 bpp，平均 PSNR 34.18 dB。CompressAI 的 QualiCLIP 更高，VVC 的 LIQE 更高，Q-ReAlign 差约 0.003。九张样例涵盖三个源和三种风格，评价范围限于这些定稿。','',
    '## 比较对象','',
    '- **A2 生成**沿用 24 张 Kodak × 22 个风格的 528 个结果。重新读取每一份已预装风格和首次发送风格的应用层码流，并校验输出 PNG 指纹后复用已有逐图评分。两种预算产生同一张图。全参考指标对原始 Kodak。', 
    '- **原照传输**复用既有实验的 24 张完整分辨率原照、VVC 和 CompressAI 码流、解码图及指标。按每次 A2 请求的预算重新配对，核验源照片、码流和解码图的哈希。同一原照的 22 个风格请求经常选中同一个编码档，汇总以请求计数，独立源图数始终为 24。全参考指标对原照。',
    '- **定稿传输**本轮取 kodim03、13、23 与 Line、Pop_Art、Pixel 的九个组合。两个编码器直接编码 A2 发布 PNG，实际解码后与同一未压缩定稿计算 PSNR、SSIM 和 MS-SSIM。三项无参考指标在入选解码图上测量。这里测试的是若发送端已经持有该定稿，传送它会损失多少细节。','',
    '## 码流与评价口径','',
    '每张图 393,216 像素。bpp = 8 × 实际码流文件字节数 / 像素数。A2 包含内容描述、内容向量、请求及字段头，首次发送还计入风格向量。VVC 使用单帧码流；CompressAI 使用 bmshj2018-hyperprior 的 MSE 权重，统计完整容器头与两路熵码。双方共享基础模型或解码器。A2 的多风格连续会话另有摊销口径，详见 [A2 全量报告](../A2/report.md)。',
    '对每种编码器独立取绝对 bpp 差最小的实际档，相同差值取较低码率。下表给出实际平均 bpp 与逐请求容差覆盖数。共同命中表仅纳入两种编码都在该次 A2 预算 ±5% 内的配对。离散档导致部分样本超出预算；全样本均值同时反映这些差异。','',
    '在九张定稿上，VVC 使用 VVenC 1.13.1、medium、单帧 4:2:0，按 BT.709 limited range 转换。CompressAI 1.2.8 测量 MSE 模型的 1–8 档。逐档复核时 GPU 首轮有 5 个明显异常操作点；最终定稿对照统一采用单线程 CPU 确定性编解码，核验每个熵解码结果与模型前向重建。详见 [CompressAI 验证记录](../../experiments/a2_codec_compare/compressai_run/protocol.json) 和 [无参考模型记录](../../experiments/a2_codec_compare/nr/provenance.json)。',
    'PSNR、SSIM 和 MS-SSIM 在原尺寸 RGB 上计算。三项无参考指标为 LIQE（KonIQ）、原版 QualiCLIP 和 Q-ReAlign-Mini-0.8B，均分数越高越好。它们衡量技术画质；风格识别与主体几何保留需要另看生成图和原图。','',
    *table(summary+demo_reference),'','## 双编码器都在 ±5% 内的同样本结果','',*table(matched),'',
    '## 看图','',
    'kodim23 原照中，左侧鹦鹉朝左，右侧鹦鹉朝向它。A2 的 Pixel 图把两只鸟画成相向而立，重绘了羽毛轮廓和背景；传原照的两个编码器保留了原构图。缩略图用于看构图，demo 可点开原尺寸。','',
    '![原照、A2 Pixel、VVC 原照与 CompressAI 原照](kodim23-photo.jpg)','',
    '下图以同一 A2 定稿为输入，截取红色鹦鹉眼部相同的 128 × 128 区域，再最近邻放大两倍。两个解码器都保留了黑色瞳孔和像素阶梯。VVC 图中，头顶红绿交界处有一条更暗的细边。码率为各列实际传输值。','',
    '![A2、VVC 和 CompressAI 同区域局部](kodim23-edition-detail.png)','']
    (OUT/'report.md').write_text('\n'.join(text),encoding='utf-8')
if __name__=='__main__':main()
