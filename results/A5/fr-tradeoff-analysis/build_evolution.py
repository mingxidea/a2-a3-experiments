"""Extract published metrics and reconstruct A5 estimates from authenticated inputs."""
import argparse
import hashlib
import csv
import json
from pathlib import Path
import numpy as np
from analyze_tradeoff import read, dump


def obj(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def ranks(x):
    vals, inv, n = np.unique(x,return_inverse=True,return_counts=True)
    return ((np.cumsum(n)-n)+(n+1)/2)[inv]


def main(args):
    r=args.repo
    a4=r/'results/A4'
    k=a4/'kodak-final/evaluation'
    phase=a4/'phase1-topiq-r03'
    kod=obj(k/'kodak_report.json')
    v2=read(args.v2/'joint_fr_training_report.csv')
    legacy=obj(phase/'fr_r03_fit_legacy_baseline.json')['metrics']
    deployed=obj(phase/'phase14/fit/f0-archive/dev_seed-20261120.json')['metrics']
    runs=read(phase/'phase13/phase13_per_seed.csv')
    nr=[float(w['srcc']) for w in runs if w['mode']=='nr' and w['configuration']=='256-main10-narrow']
    freeze=next(w for w in runs if w['checkpoint_sha256']=='ed434f0fe1d28ed260f9eedb78c5a23e0184b2996571430fedb179a98d9e431b')
    tier=read(phase/'phase14/teacher-audit/dev_teacher_comparison.csv')
    labels={(z['id'],z['tier']):float(z['archived_calibrated_c']) for z in tier}
    with np.load(phase/'phase14/teacher-audit/dev_teacher.npz',allow_pickle=False) as f:
        teacher={(str(i),str(t)):float(v) for i,t,v in zip(f['id'],f['tier'],f['dino_mix'])}
    ids=sorted(i for i,t in teacher if t=='matched')
    if len(ids)!=429 or len(teacher)!=4*429:
        raise ValueError('Unexpected archived Omni dev inventory')
    omni_drop=np.mean([teacher[i,'matched']-teacher[i,'mismatched'] for i in ids])
    omni_srcc=np.corrcoef(ranks([teacher[i,'degraded'] for i in ids]),ranks([labels[i,'degraded'] for i in ids]))[0,1]
    fields=['model','omni_style_dev_srcc','omni_style_test_srcc','omni_degraded_content_srcc','omni_mismatch_mean_drop',
       'kodak_style_win_8rate','kodak_crop80_8rate','kodak_crop50_8rate','kodak_mismatch_8rate',
       'kodak_crop80_4rate','kodak_crop50_4rate','kodak_mismatch_4rate','kodak_direction_vs_archived_cls_8rate',
       'style_dev_srcc_three_seed_mean','protocol_and_missing','sources']
    rows=[]
    def item(model,**kwargs):
        row=dict.fromkeys(fields,'')
        row.update(model=model,**kwargs)
        rows.append(row)
        return row
    for name,branch in [('FR v1','Style-TOPIQ-FR-v1'),('joint-FR v2','v2-joint-with-frozen-nr-style-skip')]:
        dev,test=[next(z for z in v2 if z['split']==split and z['branch']==branch) for split in ('dev','test')]
        item(name,omni_style_dev_srcc=dev['style_srcc'],omni_style_test_srcc=test['style_srcc'],omni_mismatch_mean_drop=dev['drop'],
             protocol_and_missing='Original joint-v2 evaluation labels; 429 development / 333 sealed. Reused published summary only. No separate content output or comparable eight-rate Kodak evaluation.',
             sources='results/A3/joint-topiq-fr/joint_fr_training_report.csv')
    r2=item('FR R02 joint',omni_style_dev_srcc=legacy['joint_against_pure_style_macro']['srcc'],
            omni_mismatch_mean_drop=legacy['joint_matched_gt_wrong']['mean_difference'],
            protocol_and_missing='Calibrated R02/R03 labels. Four-rate condition comparisons have 960 images. Eight-rate conditions absent from R02 archive.',
            sources='A4/phase1-topiq-r03/fr_r03_fit_legacy_baseline.json; A4/kodak-final/evaluation/kodak_report.json')
    r2c=item('FR R02 content',omni_degraded_content_srcc=legacy['content_against_archive']['degraded']['srcc'],
             protocol_and_missing='Scalar content head; style rank metrics do not apply.',
             sources='A4/phase1-topiq-r03/fr_r03_fit_legacy_baseline.json; A4/kodak-final/evaluation/kodak_report.json')
    legacy_dev=obj(r/'results-fr-r02/dev-report.json')
    selected=legacy_dev['candidates'][legacy_dev['selection']['selected']]
    r2c['omni_mismatch_mean_drop']=selected['content_head_reference_sensitivity']['mismatched']['mean_matched_minus_other']
    r2c['sources']+='; results-fr-r02/dev-report.json'
    r3c=item('FR R03 content',omni_degraded_content_srcc=deployed['content_against_archive']['degraded']['srcc'],
             omni_mismatch_mean_drop=deployed['content_matched_gt_control']['mismatched']['mean_difference'],
             protocol_and_missing='Fixed deployment seed; pre-existing development and eight-rate external measurements.',
             sources='A4/phase1-topiq-r03/phase14/fit/f0-archive/dev_seed-20261120.json; A4/kodak-final/evaluation/kodak_report.json')
    r3j=item('FR R03 joint',omni_style_dev_srcc=deployed['joint_against_pure_style']['macro']['srcc'],
             omni_mismatch_mean_drop=deployed['joint_matched_gt_wrong']['mean_difference'],
             protocol_and_missing='Fixed deployment seed; source archive does not report a new sealed-test evaluation.',
             sources=r3c['sources'])
    a5=item('A5 NR R03 + DINO spatial',omni_style_dev_srcc=freeze['srcc'],omni_degraded_content_srcc=omni_srcc,
            omni_mismatch_mean_drop=omni_drop,style_dev_srcc_three_seed_mean=np.mean(nr),
            protocol_and_missing='NR for style, native DINO mix for content. Omni degraded SRCC compares native mix to archived calibrated DINO CLS, an agreement between related proxies. Drop is native similarity, on a different scale from joint preference.',
            sources='A4/phase1-topiq-r03/phase13/phase13_per_seed.csv; A4/phase1-topiq-r03/phase14/teacher-audit/dev_teacher.npz and dev_teacher_comparison.csv; A4/kodak-final/evaluation/kodak_report.json and kodak_rate_pairs.csv; A5/decoupled-eval/kodak24_dino_conditions.csv')
    for row,name in [(r2,'fr_r02_joint'),(r2c,'fr_r02_content'),(r3j,'fr_r03_joint'),(r3c,'fr_r03_content')]:
        row['kodak_direction_vs_archived_cls_8rate']=kod['rate_comparisons']['archived_dino_cls']['metrics'][name]['estimate']
        if name in kod['style_selectivity']['metrics']:
            row['kodak_style_win_8rate']=kod['style_selectivity']['metrics'][name]['estimate']
        for tag,heading in [('8rate','condition_comparisons'),('4rate','historical_four_rate_conditions')]:
            for c in ['crop80','crop50','mismatched']:
                data=kod[heading][c]['target_head_and_content']['metrics']
                if name in data:
                    field='mismatch' if c=='mismatched' else c
                    row[f'kodak_{field}_{tag}']=data[name]['estimate']
    a5['kodak_style_win_8rate']=kod['style_selectivity']['metrics']['nr_r03']['estimate']
    pairs=read(k/'kodak_rate_pairs.csv')
    delta=np.array([[float(z['archived_dino_cls_higher_minus_lower']),float(z['dino_mix_higher_minus_lower'])] for z in pairs])
    a5['kodak_direction_vs_archived_cls_8rate']=(delta[:,0]*delta[:,1]>0).sum()/(delta[:,0]!=0).sum()
    r2_path=args.conditions.with_name('r02_replayed_conditions.csv') if args.conditions else None
    if r2_path and r2_path.is_file():
        receipt=obj(r2_path.with_name('r02_replay_receipt.json'))
        if hashlib.sha256(r2_path.read_bytes()).hexdigest()!=receipt['sha256'] or max(receipt['intact_max_abs'].values())>2e-5:
            raise ValueError('R02 receipt failed exact input or intact control')
        replay=read(r2_path)
        for row,name in [(r2,'fr_r02_joint'),(r2c,'fr_r02_content')]:
            scores={(z['id'],z['condition']):float(z[name]) for z in replay}
            if len(scores)!=7680:
                raise ValueError('Incomplete R02 replay')
            for c,field in [('crop80','crop80'),('crop50','crop50'),('mismatched','mismatch')]:
                row[f'kodak_{field}_8rate']=np.mean([v>scores[i,c] for (i,t),v in scores.items() if t=='intact'])
            row['sources']+='; A5/decoupled-eval/r02_replayed_conditions.csv'
        r2['protocol_and_missing']='Calibrated R02/R03 development labels. Historical four-rate controls use 960 images. A5 replays 1,920 images for the complete eight-rate perturbation test.'
    if args.conditions and args.conditions.exists():
        points=read(args.conditions)
        scores={(z['id'],z['condition']):float(z['dino_mix']) for z in points}
        if len(scores)!=7680:
            raise ValueError('Incomplete A5 conditions')
        for c,field in [('crop80','crop80'),('crop50','crop50'),('mismatched','mismatch')]:
            a5[f'kodak_{field}_8rate']=np.mean([v>scores[i,c] for (i,t),v in scores.items() if t=='intact'])
    else:
        a5['protocol_and_missing']+=' A5 Kodak crop/mismatch awaiting verified conditions.'
    dump(args.output/'fr_evolution_and_tradeoff.csv',rows)
    report_path=args.output/'fr_tradeoff_report.md'
    header='## 历代评价的适用范围'
    historical=report_path.read_text(encoding='utf-8').split(header)[0].replace('\\n','\n').rstrip()
    additional=f'''{header}

FR v1 与 joint-FR v2 在旧版标签上的开发纯风格 SRCC 为 {float(rows[0]['omni_style_dev_srcc']):.4f} 与 {float(rows[1]['omni_style_dev_srcc']):.4f}，封存汇总为 {float(rows[0]['omni_style_test_srcc']):.4f} 与 {float(rows[1]['omni_style_test_srcc']):.4f}。后续系列使用校准标签。表中封存值直接读取历史汇总，新分析仅使用 Omni 开发集。

R02 联合头和 R03 联合头在新版开发标签上的 SRCC 为 {r2['omni_style_dev_srcc']:.4f} 和 {r3j['omni_style_dev_srcc']:.4f}。R03 内容头在 429 个 Omni 开发样本上的完整胜 crop80 比例为 {deployed['content_matched_gt_control']['crop80']['win_rate']:.2%}，在 Kodak 八档的 1,920 个接收图上为 {r3c['kodak_crop80_8rate']:.2%}。该头在 Kodak 上的错配判别为 {r3c['kodak_mismatch_8rate']:.2%}，联合分压缩至 {r3j['kodak_mismatch_8rate']:.2%}。这些量分别反映跨域差异与联合输出对扰动的敏感性。两组数据的图像内容、退化过程及输入参考也同时改变，因此跨域差异本身无法单独归因于骨干架构。

A5 保留的 NR R03 固定种子开发 SRCC 为 {float(freeze['srcc']):.5f}，同配置三个种子均值为 {np.mean(nr):.5f}。固定风格轴的 Kodak 跨风格胜率为 {a5['kodak_style_win_8rate']:.2%}。DINO 空间内容轴与历史 DINO CLS 在八档同源跨码率对中同向 {a5['kodak_direction_vs_archived_cls_8rate']:.2%}；该检验度量相关代理量的方向一致性。表中四档裁切列各有 960 对，八档列各有 1,920 对；空白单元表示缺少对应条件归档或该指标不适用于该输出。'''
    if a5['kodak_crop80_8rate']!='':
        additional+=f"\n\n完整接收图在原生 DINO 空间混合轴上胜 crop80、crop50、错配参考的比例分别为 {a5['kodak_crop80_8rate']:.2%}、{a5['kodak_crop50_8rate']:.2%}、{a5['kodak_mismatch_8rate']:.2%}。相对 R03 内容头，DINO 混合轴对错配更敏感，但两档裁切的严格胜率均较低。两轴分开呈现保留了风格与内容各自的方向，裁切敏感性仍是单独的改进目标。"
    report_path.write_text(historical+'\n\n'+additional+'\n',encoding='utf-8')
    print('Omni development mix vs archived degraded content:',omni_srcc,'; fixed NR dev:',freeze['srcc'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--v2',required=True,type=Path)
    p.add_argument('--conditions',type=Path)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    main(p.parse_args())