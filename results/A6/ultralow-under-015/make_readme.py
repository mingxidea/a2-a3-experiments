"""Generate the A6 delivery report from the completed experiment tables."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter
from decimal import Decimal
from pathlib import Path

TAGS = ('R_text','R005','R0075','R010','R015','R020','R035','R055','R080','R120','R160','R220')
BUDGETS = ('0.005','0.0075','0.010','0.015','0.020','0.035','0.055','0.080','0.120','0.160','0.220')
FAMILIES = ('A3','vtm_yuv444','mbt2018','cheng2020-anchor')
CONTRASTS = ('R005-R_text','R0075-R005','R010-R0075','R010-R015')
PIXELS = 393216


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'Empty input: {path}')
    return rows


def checked_index(rows, key, expected=None):
    result = {key(row):row for row in rows}
    if len(result)!=len(rows):
        raise ValueError('Duplicate table keys')
    if expected is not None and set(result)!=set(expected):
        raise ValueError(f'Unexpected table keys: {set(result)^set(expected)}')
    return result


def num(row, key):
    v=float(row[key])
    if not math.isfinite(v):
        raise ValueError(f'Nonfinite {key}: {v}')
    return v


def textnum(row, key, digits=5):
    try:
        return f'{num(row,key):.{digits}f}'
    except (ValueError, TypeError):
        return '—'


def table(headers, rows):
    cells=['| '+' | '.join(map(str,row))+' |' for row in (headers,['---']*len(headers),*rows)]
    return '\n'.join(cells)


def ci(row):
    lo,hi=num(row,'ci95_low'),num(row,'ci95_high')
    if lo>hi:
        raise ValueError('Reversed CI')
    sign='全为正' if lo>0 else ('全为负' if hi<0 else '包含 0')
    return f"{num(row,'delta'):+.5f} [{lo:+.5f}, {hi:+.5f}]",sign


def counts(row):
    n=int(row['n_pairs'])
    w,t,l=(int(row[k]) for k in ('wins','ties','losses'))
    if w+t+l!=n:
        raise ValueError('Inconsistent paired outcomes')
    return f'{w}/{t}/{l}',n


def flag(x):
    if str(x).lower() not in ('true','false','1','0'):
        raise ValueError(f'Invalid flag: {x}')
    return str(x).lower() in ('true','1')


def report(root):
    refs=read(root/'phase0_reframe_check.csv')
    audit=read(root/'packet_audit_a3r4.csv')
    summary=checked_index(read(root/'summary_12rate_full_spectrum.csv'),lambda r:r['tag'],TAGS)
    pairs=checked_index(read(root/'paired_gains_ultralow.csv'),lambda r:('-'.join(part.strip() for part in r['contrast'].split('-')),r['metric']))
    expected={(Decimal(b),f) for b in BUDGETS for f in FAMILIES}
    fronts=checked_index(read(root/'benchmark_005_to_220_frontiers.csv'),lambda r:(Decimal(r['budget']),r['codec']),expected)
    points=read(root/'a3_ultralow_points.csv')
    gate=json.loads((root/'phase0_gate.json').read_text(encoding='utf-8'))
    sources={r['source'] for r in refs}
    styles={r['style'] for r in points}
    if len(sources)!=24 or len(styles)!=10 or len(refs)!=24:
        raise ValueError('Unexpected Kodak source/style grid')
    checked_index(points,lambda r:(r['tag'],r['source'],r['style']),((t,s,k) for t in TAGS[:4] for s in sources for k in styles))
    checked_index(audit,lambda r:(r['tag'],r['source']),((t,s) for t in TAGS[:4] for s in sources))
    for tag,r in summary.items():
        if (int(r['sources']),int(r['styles']),int(r['images']))!=(24,10,240):
            raise ValueError(f'Incomplete summary for {tag}')
    nsrc=len(sources)
    total_images=sum(int(r['images']) for r in summary.values())
    cap10=int(Decimal('0.010')*PIXELS/8)
    old=[int(r['a3r3_installed_bytes']) for r in refs]
    new=[int(r['a3r4_installed_bytes']) for r in refs]
    savings=[a-b for a,b in zip(old,new)]
    within=sum(n<=cap10 for n in new)
    tests=('payload_identical','cdf_identical','caption_identical','metadata_identical')
    exact=sum(num(r,'max_abs_error')==0 and all(flag(r[k]) for k in tests) for r in refs)
    packets=[]
    for tag in TAGS[:4]:
        rows=[r for r in audit if r['tag']==tag]
        def extent(k):
            vals=[int(x[k]) for x in rows]
            return f'{min(vals)}–{max(vals)}'
        caps={int(r['budget_cap_bytes']) for r in rows}
        if len(caps)!=1:
            raise ValueError(f'Inconsistent cap for {tag}')
        valid=sum(int(r['installed_bytes'])<=int(r['budget_cap_bytes']) for r in rows)
        nonzero_ok=sum((int(r['nonzero_coefficients'])>=int(r['min_nonzero']) and int(r['rans_payload_bytes'])>0)
                       if tag!='R_text' else (int(r['nonzero_coefficients'])==0 and int(r['rans_payload_bytes'])==0 and int(r['offset'])==0)
                       for r in rows)
        lossless=sum(num(r,'max_abs_error')==0 and flag(r['caption_lossless']) for r in rows)
        packets.append([tag,caps.pop(),extent('installed_bytes'),extent('rans_payload_bytes'),extent('nonzero_coefficients'),
                        f'{valid}/{len(rows)}',f'{nonzero_ok}/{len(rows)}',f'{lossless}/{len(rows)}'])
    panel=[]
    for tag in TAGS:
        row=summary[tag]
        panel.append([tag]+[textnum(row,k+'_mean') for k in ('installed_bpp','first_use_bpp','dino_mix','lpips_cpu',
            'official_topiq_nr_cpu','liqe_cpu','clip_i_cpu','csd_cpu','csd_top1','nr_r03_target_style_score','nr_r03_selectivity')]+[int(row['images'])])
    paired=[]
    for contrast in CONTRASTS:
        dino,lp=[pairs[contrast,m] for m in ('dino_mix','lpips_cpu')]
        d,ds=ci(dino)
        l,ls=ci(lp)
        w,n=counts(dino)
        if n!=nsrc*len(styles) or counts(lp)[1]!=n:
            raise ValueError(f'Incomplete matched pairs for {contrast}')
        paired.append([contrast,n,d,ds,w,l,ls])
    budget_rows=[]
    for b in BUDGETS:
        for family in FAMILIES:
            r=fronts[Decimal(b),family]
            covered=int(r['coverage_sources'])
            full=flag(r['coverage_full'])
            if full != (covered==nsrc):
                raise ValueError('Invalid full-coverage flag')
            if covered and num(r,'actual_bpp_max')>float(b)+1e-12:
                raise ValueError(f"Invalid budget {b}/{family}: {r['actual_bpp_max']}")
            budget_rows.append([b,family,r['setting'] or '—',f'{covered}/{nsrc}',r['selected_by'],
                *[textnum(r,k) for k in ('actual_bpp_mean','actual_bpp_max','dino_mix_mean','lpips_mean','official_topiq_nr_mean','liqe_mean')]])
    tiny=[]
    for f in FAMILIES:
        r=fronts[Decimal(BUDGETS[0]),f]
        tiny.append(f"{f} {textnum(r,'dino_mix_mean',4)}（{r['coverage_sources']}/{nsrc} 源，{r['setting'] or '无符合预算的设定'}）")
    pilot_gate=gate['verdicts']['dino_mix']
    pilot_delta=float(pilot_gate['delta'])
    if flag(gate['primary_pass'])!=(pilot_delta>0):
        raise ValueError('Pilot primary_pass disagrees with signed DINO contrast')
    gate_rows=[]
    for name,v in gate['verdicts'].items():
        delta=float(v['delta'])
        direction='持平' if delta==0 else ('改善' if flag(v['better']) else '下降')
        gate_rows.append([name,f"{v['r_text']:.5f}",f"{v['r005']:.5f}",f'{delta:+.5f}',direction])
    representative={p.relative_to(root/'a3-ultralow-images').as_posix() for p in (root/'a3-ultralow-images').glob('*/*.png')}
    expected_rep={f'{s}-{t}/{st}.png' for s in ('kodim03','kodim23') for t in TAGS[:4] for st in styles}
    rep=f'{len(representative & expected_rep)}/{len(expected_rep)} 张，其他路径 {len(representative-expected_rep)} 张'
    core=pairs['R005-R_text','dino_mix']
    band,bandsign=ci(core)
    upper=pairs['R010-R015','dino_mix']
    comparison,sign=ci(upper)
    cost_change=(num(summary['R010'],'installed_bpp_mean')/num(summary['R015'],'installed_bpp_mean')-1)*100
    r005_payload=[int(r['rans_payload_bytes']) for r in audit if r['tag']=='R005']
    pilot_count='3 个试点来源'
    pilot_path=root/'phase0_points.csv'
    if pilot_path.is_file():
        pilot_points=read(pilot_path)
        pilot_count=f"{len({r['source'] for r in pilot_points})} 个试点来源，{len(pilot_points)} 张图"
    seedset={int(r['seed']) for r in summary.values()}|{int(r['seed']) for r in pairs.values()}
    if len(seedset)!=1:
        raise ValueError('Inconsistent bootstrap seed')
    return f"""# Kodak24 极低码率实验 A6

A3R4 保留 R015 内容载荷并更换封装后，安装字节从 {min(old)}–{max(old)} B 降到 {min(new)}–{max(new)} B，平均节省 {statistics.mean(savings):.1f} B。同内容重封装的平均码率为 **{8*statistics.mean(new)/PIXELS:.5f} bpp**，其中 **{within}/{nsrc}** 个源符合 0.010 bpp 的 {cap10} B 上限。下表的 R010 是按预算重新拟合的方案。

**R005 相对纯文本锚点。** 在 {core['n_pairs']} 个同源同风格配对上，DINO 空间混合分的均值差与 95% 区间为 **{band}**，区间{bandsign}。R005 携带 {min(r005_payload)}–{max(r005_payload)} B 实测 rANS 载荷。这个实验检验加入内容向量后指标如何变化；度量的分辨极限、主观偏好及等效性均需要相应的独立实验。

**R010 与 R015。** 实际平均 installed bpp 的相对变化为 {cost_change:+.2f}%，DINO 空间混合分差为 {comparison}，区间{sign}。这里报告的是配对差；当前实验没有预设等效界值。

## 同内容重封装与码包

{exact}/{nsrc} 个源同时满足解码最大绝对误差为零、载荷、CDF、caption 与元数据一致。A3R4 按顺序保存 magic、共享配置编号、图像尺寸、float64 量化步长、offset、flags、caption、CDF 内节点、rANS 载荷和 CRC32。完整字段和解码规则见 `codec_a3r4.py`。

{table(['档位','上限 B','实际安装 B','rANS 载荷 B','非零系数','满足字节上限','满足该档系数及载荷约束','解码零误差且 caption 一致'],packets)}

每源每档审计一个码包，共 {len(audit)} 个。每个原图的像素分母为 {PIXELS:,}。installed bpp 计入已安装风格时实际发送的整包字节，first-use bpp 计入首次发送所需的风格信息。R_text 的内容载荷为零时，caption 和封装仍占字节。

## 试点结果

{pilot_count}。预设主门槛为 R005 的 DINO 空间混合均分严格高于 R_text。试点差值 {pilot_delta:+.5f}，主门槛 **{'通过' if flag(gate['primary_pass']) else '未通过'}**。码包约束 **{'通过' if flag(gate['packets_ok']) else '未通过'}**。后续 24 源统计见下节。

{table(['试点指标','R_text','R005','差值','依指标方向的变化'],gate_rows)}

## 全谱结果

本轮四档新增 {len(points)} 条逐图记录，加上八档归档，共 {total_images} 条。先在每个源内对 10 种风格等权，再对 24 源等权。表中为均值，完整均值、源间标准差及 95% 区间见 `summary_12rate_full_spectrum.csv`。

{table(['档位','installed bpp','first-use bpp','DINO mix ↑','LPIPS ↓','TOPIQ-NR ↑','LIQE ↑','CLIP-I ↑','CSD ↑','CSD Top-1 ↑','NR 目标风格 ↑','NR 风格选择性 ↑','图数'],panel)}

### 同源同风格配对增益

每行采用“左档减右档”，区间由 24 个源配对 bootstrap 10,000 次计算，种子 {seedset.pop()}。DINO 胜平负按逐图配对计。LPIPS 的均值差和区间保留原始距离单位，负值表示距离降低。配对 CSV 的 LPIPS 胜数按左档距离更低计。

{table(['对照','配对数','Δ DINO [95% CI]','DINO 区间','DINO 胜/平/负','Δ LPIPS [95% CI]','LPIPS 区间'],paired)}

### 预算切面

≤0.005 installed bpp 时，各家族所选设定的 DINO 空间混合均分为 {'；'.join(tiny)}。VTM、MBT2018 与 Cheng2020-anchor 重建原照，A3 输出目标风格图。表中每个家族按选择列取一个设定，可逐指标比较该设定的结果。比较完整 Kodak24 时需满足 24/24 源且实际最大码率不超过预算。

{table(['预算 bpp','家族','设定','覆盖','选择指标','实测均值 bpp','实测最大 bpp','DINO mix ↑','LPIPS ↓','TOPIQ-NR ↑','LIQE ↑'],budget_rows)}

## 接收图

![0.005 bpp 下两张源图的十种风格](fig_r005_ten_styles.jpg)

[960 张接收图的逐图索引](receiver-images.csv) 记录每张图的档位、风格、SHA-256 和存放位置。[两张源图的 80 张独立 PNG](a3-ultralow-images/) 可直接查看，[其余 22 张源图的 880 张 PNG](receiver-archives/) 按源图分包，每包四档十风格，保留逐图接收凭据。[两源与常规编码器并排图](fig_kodim03_kodim23_005_vs_baselines.png) 标出了各方法的实际字节数。

## 图表与复核

- `fig_ultralow_005_to_220_pareto.png` 和同名 PDF 展示全谱结果。`fig_kodim03_kodim23_005_vs_baselines.png` 提供两个源的视觉对照。
- `a3-ultralow-images/` 的代表性图像来自 kodim03、kodim23、四档和十种风格，实存 {rep}。
- `phase0_reframe_check.csv` 和 `packet_audit_a3r4.csv` 提供重封装及码包审计。`paired_gains_ultralow.csv` 保留全部指标的配对统计。`benchmark_005_to_220_frontiers.csv` 与 `baselines/` 可复核编解码设定及实际码率。
- 实验入口为 `run_ultralow.py`（fit、prepare、render、collect、audit）、`evaluate_ultralow.py --mode points`、`build_points_12rate.py`、`aggregate_a6.py --strict-tags`。交付核验使用 `python verify_a6.py --delivery . --deep`，以实际日志为准。
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delivery',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    content=report(args.delivery)
    out=args.output or args.delivery/'README.md'
    out.write_text(content,encoding='utf-8')
    print(f'wrote {out} ({len(content)} characters)')


if __name__=='__main__':
    main()

