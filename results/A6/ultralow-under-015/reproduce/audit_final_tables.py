"""Offline validation of official NR receipts, per-image scores, and A6 aggregate means.
Final mode always requires 960 real points, 24 Kodak sources and the completed tables.
Pilot mode verifies the original three-source subset without projecting full-run statistics.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

TAGS=('R_text','R005','R0075','R010')
STYLES=('Vector','Pop_Art','LEGO','Line','Poly','Origami','Oil_Painting','3D_Chibi','Rick_Morty','Ghibli')
WEIGHTS={'topiq_nr':{'9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c'},
         'liqe':{'404c1a20ccfa75658b01f6a36ae0cc004b0a0ca8f950f5335b9e9f6d9bf186a3',
                 '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'}}
SCORE_COLUMNS=('dino_cls','dino_patch4x4_mean','dino_patch_p20','dino_mix','official_topiq_nr_cpu','liqe_cpu',
               'nr_r03_target')+tuple('nr_r03_'+s for s in STYLES)
SUMMARY_COLUMNS=('installed_bpp','first_use_bpp','dino_cls','dino_patch4x4_mean','dino_patch_p20',
                 'dino_mix','official_topiq_nr_cpu','liqe_cpu','nr_r03_target_style_score','lpips_cpu',
                 'clip_i_cpu','csd_cpu','csd_top1','csd_mean_rank','nr_r03_selectivity')


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def doc(path):
    return json.loads(path.read_text(encoding='utf8'))


def indexed(items,key):
    data={key(r):r for r in items}
    need(len(data)==len(items),'Duplicate row key in table')
    return data


def near(a,b):
    return math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-12) and math.isfinite(float(a))


def verify(points,receipt,raw,delivery,pilot=False):
    report=doc(receipt)
    up=doc(raw/'points_a5.receipt.json')
    files={'points_sha256':points,'inputs_sha256':raw/'points_inputs.csv','output_sha256':raw/'points_a5.csv'}
    for key,path in files.items():
        actual=sha(path)
        need(actual==report[key],f'Hash mismatch: {key} / {path.name}')
        if key!='points_sha256':
            need(actual==up[key],f'A5 backend receipt mismatch: {key}')
    pts=rows(points)
    count=120 if pilot else 960
    need(len(pts)==report['rows']==up['rows']==count,'Row count mismatch for evaluation scope')
    need(len(pts[0])==report['columns'],'Point columns mismatch')
    need(report['frozen'] is True and report['distinct_pids'] is True,'Invalid worker flags')
    need(set(report['workers'])==set(WEIGHTS)==set(up['official_workers']),'Missing or unexpected workers')
    pids=[]
    inventories=set()
    for name,expected in WEIGHTS.items():
        w=report['workers'][name]
        orig=up['official_workers'][name]
        for key in ('metric','pid','protocol','inventory_sha256','weights_sha256','applicable','scored','cache_hits','inferences','missing'):
            need(w[key]==orig[key],f'{name} worker provenance mismatch: {key}')
        need(w['metric']==name and set(w['weights_sha256'].values())==expected,f'{name} model digest mismatch')
        need(w['applicable']==w['scored']==count and w['missing']==0 and w['cache_hits']>=0 and w['inferences']>=0
             and w['cache_hits']+w['inferences']==count,f'{name} worker coverage mismatch')
        need(isinstance(w['pid'],int) and w['pid']>0,f'{name} pid invalid')
        for key in ('protocol','inventory_sha256'):
            need(len(w[key])==64 and all(c in '0123456789abcdef' for c in w[key]),f'{name} {key} malformed')
        pids.append(w['pid']);inventories.add(w['inventory_sha256'])
    need(len(set(pids))==2 and sorted(pids)==sorted(report['pids']),'Worker PID mismatch')
    need(len(inventories)==1,'Official workers used different image inventories')
    actual= indexed(pts,lambda r:r['id'])
    inp=indexed(rows(files['inputs_sha256']),lambda r:r['id'])
    scores=indexed(rows(files['output_sha256']),lambda r:r['id'])
    need(actual.keys()==inp.keys()==scores.keys(),'Raw score / image / final point IDs differ')
    grid=indexed(pts,lambda r:(r['source'],r['tag'],r['style']))
    sources=sorted({r['source'] for r in pts})
    if not pilot:
        need(sources==[f'kodim{i:02}' for i in range(1,25)],'Final table source roster differs')
    need(len(sources)==(3 if pilot else 24),'Source count mismatch')
    need(set(grid)=={(s,t,k) for s in sources for t in TAGS for k in STYLES},'Incomplete source/style/tag grid')
    for ident,r in actual.items():
        a,b=inp[ident],scores[ident]
        need(all(r[k]==a[k] for k in ('image','reference','style')),f'Input mapping mismatch: {ident}')
        need(all(r[k]==b[k] for k in ('style','image_sha256','reference_sha256')),f'Output image hash/label mismatch: {ident}')
        for k in SCORE_COLUMNS:
            need(near(r[k],b[k]),f'{ident}: raw A5 score mismatch for {k}')
        need(near(r['nr_r03_target_style_score'],r['nr_r03_'+r['style']]),f'{ident}: target score mismatch')
        pixels=int(r['source_pixels'])
        installed=int(r['installed_bytes'])*8/pixels
        need(pixels==393216 and near(r['installed_bpp'],installed) and float(r['first_use_bpp'])>=installed,
             f'{ident}: measured rate mismatch')
        need(all(math.isfinite(float(r[k])) for k in SUMMARY_COLUMNS),f'{ident}: missing/nonfinite metrics')
    if not pilot:
        summary=indexed(rows(delivery/'summary_12rate_full_spectrum.csv'),lambda r:r['tag'])
        need(set(summary)==set(TAGS)|{'R015','R020','R035','R055','R080','R120','R160','R220'},'Twelve-rate summary incomplete')
        for t in TAGS:
            s=summary[t]
            need(int(s['sources'])==24 and int(s['images'])==240 and int(s['styles'])==10,'Bad summary counts')
            for k in SUMMARY_COLUMNS:
                means=[statistics.fmean(float(grid[src,t,style][k]) for style in STYLES) for src in sources]
                need(near(s[k+'_mean'],statistics.fmean(means)),f'{t}/{k}: summary mean mismatch')
                need(near(s[k+'_std'],statistics.stdev(means)),f'{t}/{k}: summary std mismatch')
    return dict(scope='three-source pilot' if pilot else '24-source final',rows=count,sources=sources,pids=pids,
                per_image_raw_score_columns=len(SCORE_COLUMNS),points_sha256=sha(points),
                raw_inputs_sha256=sha(files['inputs_sha256']),raw_scores_sha256=sha(files['output_sha256']),
                summary_new_rate_metrics=(0 if pilot else 4*len(SUMMARY_COLUMNS)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--delivery',type=Path,required=True)
    p.add_argument('--raw-evaluation',type=Path,required=True,help='Directory with points_inputs.csv, points_a5.csv and points_a5.receipt.json')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--points',type=Path,help='Override the canonical point table in delivery')
    p.add_argument('--receipt',type=Path,help='Override the canonical receipt in delivery')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    result=verify(a.points or a.delivery/('phase0_points.csv' if a.pilot else 'a3_ultralow_points.csv'),
                  a.receipt or a.delivery/'official_nr_receipt.json',a.raw_evaluation,a.delivery,a.pilot)
    text=json.dumps(result,indent=2)
    if a.output:
        a.output.write_text(text+'\n',encoding='utf8')
    print(text)


if __name__=='__main__':
    main()
