"""Reproduce source-paired style/content conflict statistics from the frozen grid."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STYLES = ['Vector','Pop_Art','LEGO','Line','Poly','Origami','Oil_Painting','3D_Chibi','Rick_Morty','Ghibli']
SEED = 20261208


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def dump(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frac(n,d):
    return np.divide(n,d,out=np.full(np.shape(n),np.nan),where=d>0)


def interval(x):
    return np.nanquantile(x,[.025,.975]).tolist()


def main(args):
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    entries=read(args.metrics)
    sources=sorted(set(r['source'] for r in entries))
    rates=sorted(set(float(r['target_bpp']) for r in entries))
    values={(r['style'],r['source'],float(r['target_bpp'])):(float(r['dino_mix']),float(r['nr_r03_target_style_score'])) for r in entries}
    if (len(sources),len(rates),len(entries),len(values))!=(24,8,1920,1920):
        raise ValueError('Incomplete input grid')
    x=np.array([[[values[s,i,r] for r in rates] for i in sources] for s in STYLES])
    assert np.isfinite(x).all()
    lower,higher=np.array(list(itertools.combinations(range(8),2))).T
    diff=x[:,:,higher,:]-x[:,:,lower,:]
    up=diff[...,0]>0
    conflict=up & (diff[...,1]<0)
    eligible=up.sum(-1)
    counts=conflict.sum(-1)
    # Primary population: all 28 rate pairs for each source; secondary: conditional on content gain.
    rng=np.random.default_rng(SEED)
    draws=rng.integers(len(sources),size=(10000,len(sources)))
    delta=x[:,:,-1,:]-x[:,:,0,:]
    summary=[]
    for i,style in enumerate(STYLES):
        cond=frac(counts[i],eligible[i])
        u_ci=interval(counts[i,draws].mean(axis=-1)/28)
        c_ci=interval(np.nanmean(cond[draws],axis=-1))
        dc,ds=delta[i].mean(axis=0)
        source_ci=np.quantile(delta[i,draws].mean(axis=1),[.025,.975],axis=0)
        summary.append(dict(style=style,sources=24,all_pairs=672,content_gain_pairs=int(eligible[i].sum()),
            conflict_pairs=int(counts[i].sum()),all_pair_conflict=counts[i].mean()/28,all_pair_lo=u_ci[0],all_pair_hi=u_ci[1],
            conditional_source_equal=np.nanmean(cond),conditional_lo=c_ci[0],conditional_hi=c_ci[1],
            sources_with_content_gain=int(np.isfinite(cond).sum()),conditional_pair_pooled=counts[i].sum()/eligible[i].sum(),
            content_gain_R015_R220=dc,content_gain_lo=source_ci[0,0],content_gain_hi=source_ci[1,0],
            style_gain_R015_R220=ds,style_gain_lo=source_ci[0,1],style_gain_hi=source_ci[1,1]))
    dump(out/'conflict_by_style_r03.csv',summary)
    # Paired source-level comparison of the groups specified in the handoff.
    geom=[STYLES.index(s) for s in ('Vector','Pop_Art','Line')]
    texture=[STYLES.index(s) for s in ('Oil_Painting','Ghibli')]
    group_diff=(counts[geom].mean(axis=0)-counts[texture].mean(axis=0))/28
    ci=interval(group_diff[draws].mean(axis=1))
    cond=frac(counts,eligible)
    cg=np.nanmean(cond[geom],axis=0)-np.nanmean(cond[texture],axis=0)
    cci=interval(np.nanmean(cg[draws],axis=1))
    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.5),gridspec_kw={'width_ratios':[1.05,1.2]},layout='constrained')
    yy=np.arange(10)
    v=np.array([r['all_pair_conflict'] for r in summary])
    bounds=np.array([[r['all_pair_lo'],r['all_pair_hi']] for r in summary])
    a.errorbar(100*v,yy,xerr=100*np.array([v-bounds[:,0],bounds[:,1]-v]),fmt='o',color='#16776d',capsize=3)
    a.set(yticks=yy,yticklabels=[s.replace('_',' ') for s in STYLES],xlabel='Conflict across all rate pairs (%)',title='(a)  Content increases, style decreases')
    a.invert_yaxis()
    colors=['#13746b','#a34a21']
    for j,label in enumerate(['Content (DINO spatial)','Style (target score)']):
        # Individual-source deltas relative to its own first-rate score.
        within=(x[:,:,:,j]-x[:,:,0:1,j]).mean(axis=0)
        means=within.mean(axis=0)
        bands=np.quantile(within[draws].mean(axis=1),[.025,.975],axis=0)
        b.plot(rates,means,marker='o',label=label,color=colors[j])
        b.fill_between(rates,*bands,color=colors[j],alpha=.15)
    b.set(xlabel='Target rate (bits per original pixel)',ylabel='Change from 0.015 bpp',title='(b)  Mean within-source change',xscale='log')
    b.set_xticks(rates,labels=['.015','.020','.035','.055','.080','.120','.160','.220'],rotation=35)
    b.minorticks_off()
    b.axhline(0,color='#999999',lw=.8); b.legend(frameon=False)
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
    fig.savefig(out/'fig2_style_content_tradeoff.png',dpi=300)
    plt.close(fig)
    report=f"""# Kodak24 风格偏好与内容变化

八档共 1,920 图，24 源 × 10 风格各有 28 个码率组合。高码率使 DINO 空间混合分升高、同时使目标风格 R03 分下降的有 **{counts.sum():,}/{conflict.size:,}（{conflict.mean():.2%}）**。只计内容升高的配对，合并计数为 **{counts.sum():,}/{eligible.sum():,}（{counts.sum()/eligible.sum():.2%}）**。A4 的历史 DINO CLS 方向与这里的 dino_mix 使用不同内容量。

每个源、风格内先计算冲突率，再按源等权计算区间。图中区间采用 24 源有放回配对 bootstrap，10,000 次，种子 {SEED}；同一源下不同风格和码率的记录一同抽取。各风格 CSV 同列条件比例的源等权估计与合并计数估计。端点净增益是同源同风格 R220 减 R015。

几何组（Vector、Pop Art、Line）与纹理组（Oil Painting、Ghibli）的全部配对冲突率差为 **{group_diff.mean()*100:+.2f} 个百分点**，配对 95% CI [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]。限定内容升高后，组差 {np.nanmean(cg)*100:+.2f} 个百分点，区间 [{cci[0]*100:+.2f}, {cci[1]*100:+.2f}]。逐风格最高为 {max(summary,key=lambda row: row['all_pair_conflict'])['style']}（{max(row['all_pair_conflict'] for row in summary):.2%}）。这组分组比较仅适用于指定风格及当前来源。自动分数的分歧需与独立真人盲评合看。

![十种风格的分歧和八档平均变化](fig2_style_content_tradeoff.png)

[逐风格冲突统计](conflict_by_style_r03.csv) · [历史评价和协议口径](fr_evolution_and_tradeoff.csv)
"""
    (out/'fr_tradeoff_report.md').write_text(report,encoding='utf-8')
    print(report.splitlines()[2])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metrics',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    main(p.parse_args())