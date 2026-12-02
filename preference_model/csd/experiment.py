"""Cross-fitted image-prototype experiment and CSD B0 stop gate."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image,ImageOps
from ..data import digest,write_json
from ..scoring import normalize,preference_scores
from ..v3 import load,tags,bootstrap,fresh
from ..sensitivity import fit_scale
from scipy.stats import kendalltau
from .fetch import ROOT

OUT=Path('results/style-preferences/csd-ablation-v1')
SOURCE=Path('work/data/style-preferences-10k-v1')


def fold(group):return int(hashlib.sha256(group.encode()).hexdigest(),16)%5


def analysis_config(config):
    cfg=copy.deepcopy(config)
    cfg['styles']=[s for s in cfg['styles'] if s['id']!='pixel']
    cfg['users']=[u for u in cfg['users'] if u['id']!='user_08']
    for u in cfg['users']:u['weights'].pop('pixel',None)
    cfg['analysis_only']=True
    return cfg


def exemplars(pool,keys,exclude_fold=None):
    result={}
    for style in keys:
        candidates=sorted([r for r in pool if style in tags(r['prompt']) and
                           (exclude_fold is None or fold(r['group_id'])!=exclude_fold)],key=lambda r:r['image_id'])
        random.Random(20261116).shuffle(candidates)
        chosen=[];seen=set()
        for r in candidates:
            if r['group_id'] in seen:continue
            chosen.append(r['image_id']);seen.add(r['group_id'])
            if len(chosen)==60:break
        result[style]=chosen
    return result


def setup():
    rows=[json.loads(x) for x in (SOURCE/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    old={r['image_id'] for r in load('work/data/style-preferences-strat-v2/evaluation_ids.json')}
    forbidden={r['group_id'] for r in rows if r['image_id'] in old}
    pool=[r for r in rows if r['split']=='train' and r['group_id'] not in forbidden and tags(r['prompt'])]
    cfg=analysis_config(load('results/style-preferences/clip-1k-v3p1/profiles.json'))
    keys=[s['id'] for s in cfg['styles']]
    return rows,pool,cfg,keys


def encode(rows,output):
    import torch
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from .model import load_model
    torch.manual_seed(20261116);torch.set_num_threads(8)
    torch.backends.cudnn.benchmark=False
    model=load_model(ROOT/'pytorch_model.bin','cuda' if torch.cuda.is_available() else 'cpu')
    device=next(model.parameters()).device
    preprocess=transforms.Compose([transforms.Resize(224,interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),transforms.ToTensor(),
        transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
    def image(r):
        with Image.open(SOURCE/r['path']) as im:return preprocess(ImageOps.exif_transpose(im).convert('RGB'))
    chunks=[]
    with torch.inference_mode():
        one=image(rows[0]).unsqueeze(0).to(device)
        repeat=float((model(one)-model(one)).abs().max().cpu())
        for start in range(0,len(rows),4):
            batch=torch.stack([image(r) for r in rows[start:start+4]]).to(device)
            chunks.append(model(batch).float().cpu().numpy())
            if start%64==0:print(f'CSD encoded {min(start+4,len(rows))}/{len(rows)}',flush=True)
    features=np.concatenate(chunks)
    np.savez_compressed(output,features=features,image_ids=np.array([r['image_id'] for r in rows]))
    return features,repeat


def separation(features,exemplars_by_style,ids):
    index={iid:i for i,iid in enumerate(ids)}; stats={}
    for style,members in exemplars_by_style.items():
        own=[index[i] for i in members]; other=sorted({index[i] for k,v in exemplars_by_style.items() if k!=style for i in v}-set(own))
        if len(own)<2 or not other:
            stats[style]={'passed':False,'within':None,'cross':None};continue
        same=features[own]@features[own].T
        within=float(same[np.triu_indices(len(own),1)].mean())
        cross=float((features[own]@features[other].T).mean())
        stats[style]={'passed':within>cross,'within':within,'cross':cross,'n':len(own)}
    return stats


def feasibility():
    out=fresh(OUT);rows,pool,cfg,keys=setup();sample=exemplars(pool,keys)
    by_id={r['image_id']:r for r in rows};ids=sorted({iid for v in sample.values() for iid in v})
    write_json(out/'exemplars-b0.json',sample)
    write_json(out/'analysis_profiles.json',cfg)
    write_json(out/'manifest-b0.json',[by_id[i] for i in ids])
    try:
        features,repeat=encode([by_id[i] for i in ids],out/'features-b0.npz')
        stats=separation(features,sample,ids)
        gates={'repeat_lt_1e_5':repeat<1e-5,'dimension_768':features.shape[1]==768,
               'l2_normalized':bool(np.isfinite(features).all() and np.allclose(np.linalg.norm(features,axis=1),1,atol=1e-5)),
               'at_least_6_styles':sum(v['passed'] for v in stats.values())>=6}
        report={'stage':'B0','gates':gates,'passed':all(gates.values()),'repeat_max_difference':repeat,
                'output_dimension':int(features.shape[1]),'style_similarity':stats,'sample_images':len(ids),
                'provenance':load(ROOT/'provenance.json'),'scope':'合成画像，未经独立验证。Separation can reflect subject matter; not style disentanglement.'}
    except Exception as exc:
        report={'stage':'B0','passed':False,'error_type':type(exc).__name__,'error':str(exc),
                'scope':'Loading/inference feasibility failure; stop track B under A1 2.2. No substitute model.'}
    write_json(out/'feasibility.json',report)
    print(json.dumps(report,ensure_ascii=True))
    if not report['passed']:raise SystemExit(2)


def prototype_matrix(sample,feature_map,keys):
    return normalize(np.array([np.mean([feature_map[i] for i in sample[k]],axis=0) for k in keys]))


def fixed_sensitivity(x,rows,cfg,scale):
    c,t=scale['center'],scale['temperature']
    settings=[('S3',c,t)]+[(f'S4_{i+1}',cc,tt) for i,(cc,tt) in enumerate(( (cc,tt) for cc in (c-.01,c+.01) for tt in (t*.75,t*1.25) ))]
    base=preference_scores(x,cfg,c,t)
    top=lambda matrix,j:set(sorted(range(len(rows)),key=lambda i:(-matrix[i,j],rows[i]['image_id']))[:20])
    runs=[]
    for name,cc,tt in settings:
        scores=preference_scores(x,cfg,cc,tt);per_user={}
        for j,u in enumerate(cfg['users']):
            per_user[u['id']]={'kendall_vs_S3':float(kendalltau(base[:,j],scores[:,j]).statistic),
                'top20_overlap_vs_S3':len(top(base,j)&top(scores,j))/20,
                'p05':float(np.quantile(scores[:,j],.05)),'p95':float(np.quantile(scores[:,j],.95))}
        runs.append({'run':name,'center':cc,'temperature':tt,'per_user':per_user})
    return {'fitted_scoring':scale,'runs':runs,
            'per_user_gates':{u['id']:{'tau':all(r['per_user'][u['id']]['kendall_vs_S3']>=.9 for r in runs[1:]),
                'top20':all(r['per_user'][u['id']]['top20_overlap_vs_S3']>=.5 for r in runs[1:])} for u in cfg['users']}}


def evaluate(rows,assignments,x,cfg):
    keys=[s['id'] for s in cfg['styles']];scores=preference_scores(x,cfg)
    pred=x.argmax(axis=1);winner=[min(range(9),key=lambda j:(-s[j],cfg['users'][j]['id'])) for s in scores]
    indicators={};metrics={}
    for key in keys:
        chosen=set(assignments[key]);idx=[i for i,r in enumerate(rows) if r['image_id'] in chosen]
        groups=[rows[i]['group_id'] for i in idx]
        target=next(j for j,u in enumerate(cfg['users']) if u['primary_style']==key)
        values={'A_multilabel':[int(keys[pred[i]] in tags(rows[i]['prompt'])) for i in idx],
                'A_strict':[int(keys[pred[i]]==key) for i in idx],
                'B':[int(winner[i]==target) for i in idx]}
        metrics[key]={'n':len(idx),'groups':len(set(groups)),**{k:bootstrap(v,groups) for k,v in values.items()}}
        indicators[key]={'groups':groups,'values':values}
    confusion=np.zeros((9,9),dtype=int)
    for i,r in enumerate(rows):
        for tag in tags(r['prompt']):
            if tag in keys:confusion[keys.index(tag),pred[i]]+=1
    corr=np.corrcoef(scores.T)
    return {'metrics':metrics,'style_order':keys,'confusion':confusion.tolist(),'user_correlation':corr.tolist(),
            'cg_absorption':float((pred==keys.index('cg')).mean()),'maximum_correlation':float(corr[np.triu_indices(9,1)].max())},indicators


def paired_differences(a,b):
    result={}
    for style in a:
        assert a[style]['groups']==b[style]['groups']
        groups=a[style]['groups']
        result[style]={k:bootstrap((np.array(b[style]['values'][k])-np.array(a[style]['values'][k])).tolist(),groups)
                       for k in a[style]['values']}
    return result


def ablation():
    if not load(OUT/'feasibility.json')['passed']:raise ValueError('B0 failed; track B must stop')
    if (OUT/'ablation.json').exists():raise FileExistsError('Ablation already exists')
    rows,pool,cfg,keys=setup();by_id={r['image_id']:r for r in rows}
    evaluation=load('results/style-preferences/clip-sep-v3p1/manifest.json')
    assignments=load('results/style-preferences/clip-sep-v3p1/selection.json')['assignments']
    full=exemplars(pool,keys);fold_samples={str(f):exemplars(pool,keys,f) for f in range(5)}
    counts={f:{s:len(v) for s,v in samples.items()} for f,samples in fold_samples.items()}
    enough={s:all(counts[str(f)][s]>=10 for f in range(5)) for s in keys}
    write_json(OUT/'fold_assignments.json',{r['image_id']:{'group_id':r['group_id'],'fold':fold(r['group_id'])} for r in pool})
    write_json(OUT/'exemplars.json',{'full':full,'crossfit':fold_samples,'counts':counts,'at_least_10_per_fold':enough})
    calibration=[r for r in load('results/style-preferences/clip-1k/manifest.json') if r['split']=='train']
    required={r['image_id'] for r in evaluation+calibration}
    for sample in [full]+list(fold_samples.values()):
        required.update(i for v in sample.values() for i in v)
    required_rows=[by_id[i] for i in sorted(required)]
    # CSD sample features are reused; CLIP features are keyed by pixel hash, not row position.
    csd_cache=np.load(OUT/'features-b0.npz',allow_pickle=False)
    csd_map=dict(zip(csd_cache['image_ids'].tolist(),csd_cache['features']))
    missing=[r for r in required_rows if r['image_id'] not in csd_map]
    if missing:
        values,_=encode(missing,OUT/'features-additional.npz')
        csd_map.update({r['image_id']:f for r,f in zip(missing,values)})
    clip_pixels={}
    for folder in ['clip-1k','clip-strat-v2','clip-sep-v3p1']:
        folder=Path('results/style-preferences')/folder
        with np.load(folder/'visual_features.npz',allow_pickle=False) as c:
            clip_pixels.update({r['pixel_sha256']:f for r,f in zip(load(folder/'manifest.json'),c['features'])})
    missing=[r for r in required_rows if r['pixel_sha256'] not in clip_pixels]
    if missing:
        from ..scoring import clip_score
        clip_score(missing,SOURCE,Path('work/models/preferences/clip-vit-base-patch32'),OUT/'clip-missing',cfg)
        with np.load(OUT/'clip-missing/visual_features.npz',allow_pickle=False) as c:
            clip_pixels.update({r['pixel_sha256']:f for r,f in zip(missing,c['features'])})
    clip_map={r['image_id']:clip_pixels[r['pixel_sha256']] for r in required_rows}
    np.savez_compressed(OUT/'all-features.npz',image_ids=np.array(sorted(required)),
        clip=np.array([clip_map[i] for i in sorted(required)]),csd=np.array([csd_map[i] for i in sorted(required)]))
    keep=[i for i,s in enumerate(load('results/style-preferences/clip-sep-v3p1/profiles.json')['styles']) if s['id']!='pixel'] if Path('results/style-preferences/clip-sep-v3p1/profiles.json').exists() else [i for i,s in enumerate(load('results/style-preferences/clip-1k-v3p1/profiles.json')['styles']) if s['id']!='pixel']
    x0=np.load('results/style-preferences/clip-sep-v3p1/style_similarities.npy',allow_pickle=False)[:,keep]
    matrices={'R0':x0};configs={'R0':copy.deepcopy(cfg)};scales={'R0':cfg['scoring']}
    for run,feature_map in [('R1',clip_map),('R2',csd_map)]:
        full_prototypes=prototype_matrix(full,feature_map,keys)
        cal_x=np.array([feature_map[r['image_id']] for r in calibration])@full_prototypes.T
        scales[run]=fit_scale(cal_x,calibration)
        cfg_run=copy.deepcopy(cfg);cfg_run['scoring']=scales[run];configs[run]=cfg_run
        fold_protos={f:prototype_matrix(s,feature_map,keys) for f,s in fold_samples.items()}
        matrices[run]=np.array([feature_map[r['image_id']]@fold_protos[str(fold(r['group_id']))].T for r in evaluation])
    reports={};indicators={};sens={}
    for run in ['R0','R1','R2']:
        reports[run],indicators[run]=evaluate(evaluation,assignments,matrices[run],configs[run])
        sens[run]=fixed_sensitivity(matrices[run],evaluation,configs[run],scales[run])
        folder=fresh(OUT/run);write_json(folder/'sensitivity.json',sens[run]);write_json(folder/'profiles.json',configs[run])
        np.save(folder/'style_similarities.npy',matrices[run])
    e5=['anime','cg','oil','cyberpunk','photo']
    bpass=lambda style:reports['R2']['metrics'][style]['B']['estimate']>=.35 and reports['R2']['metrics'][style]['B']['ci95'][0]>=.15
    e5_preserved=all(bpass(s) and enough[s] for s in e5)
    rescue={}
    for style in ['watercolor','art_nouveau','comic','sketch']:
        uid=next(u['id'] for u in cfg['users'] if u['primary_style']==style)
        g=sens['R2']['per_user_gates'][uid]
        local=bpass(style) and g['tau'] and g['top20'] and enough[style]
        rescue[style]={'B_gate':bpass(style),'tau':g['tau'],'top20':g['top20'],'adequate_prototypes':enough[style],
                       'decision':'train_rescue' if local and e5_preserved else 'local_improvement_only' if local else 'not_rescued'}
    report={'runs':reports,'differences':{'R1-R0':paired_differences(indicators['R0'],indicators['R1']),
        'R2-R1':paired_differences(indicators['R1'],indicators['R2']),'R2-R0':paired_differences(indicators['R0'],indicators['R2'])},
        'scales':scales,'rescue':rescue,'E5_B_preserved':e5_preserved,'evaluation_images':len(evaluation),
        'encoded_unique_images':len(required),'prototype_adequacy':enough,
        'limitations':['合成画像，未经独立验证。','Adaptive train-only evidence; keyword-selected image prototypes share label source and can carry subject matter, structurally favoring R1/R2.',
            'R2-R1 changes encoder family and capacity (ViT-B/32 to ViT-L/14); it does not isolate CSD training objective from model size.',
            'Full prototypes may include calibration images; fitting is numerical only. Evaluation uses prompt-group out-of-fold prototypes.',
            'No track A configuration replacement; v4 and new heldout evaluation need a separate decision.']}
    write_json(OUT/'ablation.json',report)
    lines=['# [A1-轨道B] CSD 九风格消融','','合成画像，未经独立验证。图像原型与关键词标签同源，并可能带入题材；本实验只提供适应性训练证据。','','|风格|R0 B|R1 B|R2 B [95% CI]|R2−R1 [95% CI]|','|---|---:|---:|---|---|']
    for s in keys:
        v=[reports[r]['metrics'][s]['B']['estimate'] for r in ['R0','R1','R2']];b=reports['R2']['metrics'][s]['B'];d=report['differences']['R2-R1'][s]['B']
        lines.append(f"|{s}|{v[0]:.3f}|{v[1]:.3f}|{v[2]:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]|{d['estimate']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]|")
    lines+=['',f'E5 B preserved: {e5_preserved}', '',json.dumps(rescue,ensure_ascii=False,indent=2),'',*report['limitations']]
    (OUT/'ablation.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'rescue':rescue,'E5_B_preserved':e5_preserved},ensure_ascii=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['feasibility','ablation']);a=p.parse_args()
    (feasibility if a.stage=='feasibility' else ablation)()
