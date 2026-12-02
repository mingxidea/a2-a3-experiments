"""Write audited real-rate comparisons for the three selected Kodak photographs."""
import json
from statistics import mean
from measure_phase1 import FROZEN, OUT, SOURCES, METHODS, rows
from publish_phase1 import OPERATING_POINTS, CODECS


def main():
    data=json.loads((OUT/'demo_data.json').read_bytes())
    a2=[v for s in data['sources'].values() for v in s['a2'].values()]
    lines=['# A2 精选三图实码流对照', '',
           '样本为 kodim03、kodim13、kodim23。每图四种风格，共 12 张 A2 输出。原照传输每个编码器各有 3 个独立输入。'
           '所有 PSNR 和 SSIM 以原照为参考，A2 的有意风格变化也计入误差。', '',
           '## 实测码率和画质', '',
           '对每张原照、每个编码器分别取最接近目标 bpp 的实测点，等距时取较低档。命中数统计实际 bpp 落入目标 ±5% 的原照。'
           '三档 A2 对应同一批图像，变化来自内容包和风格库的复用。', '',
           '| 工作点 | 方法 | 图数 | ±5% 命中 | 平均实测 bpp | LIQE | QualiCLIP | Q-ReAlign | PSNR (dB) | SSIM |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    keys=('bpp',*METHODS,'psnr','ssim')
    def append(op,codec,g,hits):
        values=[f'{mean(float(r[k]) for r in g):.5f}' if g and all(r.get(k) is not None for r in g) else '—' for k in keys]
        lines.append('| '+' | '.join([op,codec,str(len(g)),hits,*values])+' |')
    for op,meta in OPERATING_POINTS.items():
        append(op,'A2',[dict(r,bpp=r['operating_points'][op]['bpp']) for r in a2],'—')
        for codec in CODECS:
            group=[]
            for source in data['sources'].values():
                m=source['codecs'][codec]['matches'][op]
                if m:
                    group.append(m['point'])
            hits=sum(abs(p['bpp']/meta['target_bpp']-1)<=0.05 for p in group)
            append(op,codec,group,f'{hits}/{len(group)}' if group else '—')
    if all(len(s['codecs'][key]['all_points'])==count for s in data['sources'].values()
           for key,count in [('vtm_yuv444',7),('mbt2018',8),('cheng2020-anchor',6)]):
        lines+=['','在约 0.68 bpp 档，三图上 VTM 和 mbt2018 的平均 PSNR 都约 36.5 dB；进入目标 ±5% 的原照分别只有 2 张和 1 张。'
                '在约 0.03 bpp 档，VTM 的三图均值接近预算，但三张单图都落在 ±5% 区间外。'
                'mbt2018 和 Cheng 在每张图上的最低档均超过低档目标。逐张解读可保留平均值掩盖的码率偏差。', '',
                'A2 的 0.030805 bpp 来自同时传 528 张不同风格输出的缓存场景。'
                '上述传统编码器和学习编码器传回的是 Kodak 原照。比较同一张风格成品的传输效率需看 Track B，以该成品为参考。']
    lines+=['','## 计费复核','']
    for row in rows(FROZEN/'batch-rates.csv'):
        bank=row['starting_bank']
        p=FROZEN/'streams'/f'kodak24.{bank}.bin'
        size=p.stat().st_size
        assert size == int(row['bytes'])
        rate=size*8/(393216*528)
        assert abs(rate-float(row['bpp_per_output_pixel']))<1e-10
        lines.append(f'- 全库 {bank} 实码流 {size:,} 字节，528 张输出合计 {393216*528:,} 像素，{rate:.6f} bpp。')
    for r in rows(FROZEN/'sessions.csv'):
        if r['source'] not in SOURCES:
            continue
        size=(FROZEN/'streams'/r['source']/'all22.first-use.bin').stat().st_size
        assert size==int(r['first_use_22_bytes'])
        assert abs(float(r['first_use_22_bpp_per_output'])-size*8/(393216*22))<1e-10
        lines.append(f"- {r['source']} 空库首次连续请求 22 种风格，共 {size:,} 字节，按输出摊销 {float(r['first_use_22_bpp_per_output']):.6f} bpp。")
    lines+=['','## 实验矩阵与覆盖','', '| 编码器 | 每图预设档位 | 计划点数 | 已有独立点数 |','|---|---|---:|---:|']
    for codec,settings,count in [('vtm_yuv444','QP 22、27、32、37、42、47、51',7),('mbt2018','MSE q1–8',8),('cheng2020-anchor','MSE q1–6',6)]:
        actual=sum(len(s['codecs'][codec]['all_points']) for s in data['sources'].values())
        lines.append(f'| {codec} | {settings} | {3*count} | {actual} |')
    lines+=['','Track A 全量为 24 × 21 = 504 个编码点，包含本表的 63 点。Track B 全量为 528 × 21 = 11,088 个编码点，输入为 A2 风格成品，PSNR/SSIM 应以该成品为参考。','',
    '[局部裁切及视觉观察](visual-review.md) · [逐点测量](measurements.csv) · [逐图最近档及覆盖范围](demo_data.json) · [离线看图](index.html) · [独立评分进程](nr_cache/runs.jsonl) · [交付核验记录](verification.json)','']
    (OUT/'review.md').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__':
    main()


