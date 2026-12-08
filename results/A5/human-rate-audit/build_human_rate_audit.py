"""Build a seeded 60-pair offline audit. Use the public/ directory for reviewers."""
import argparse
import base64
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

STYLES = ['Vector','Pop_Art','LEGO','Line','Poly','Origami','Oil_Painting','3D_Chibi','Rick_Morty','Ghibli']
STEPS = [('R015','R055'),('R055','R120'),('R120','R220')]
SCORES = dict(bpp='installed_bpp',dino_mix='dino_mix',nr_r03='nr_r03_target_style_score',
              fr_r03_joint='fr_r03_target_joint_score',fr_r03_content='fr_r03_content_prediction')
SEED = 20261208


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(points):
    rng = random.Random(SEED)
    by_key = {(r['source'],r['style'],r['tag']):r for r in points}
    if len(by_key) != 1920 or len(points)!=1920:
        raise ValueError('Expected complete 1920-cell inventory')
    draw = []
    sources = sorted({k[0] for k in by_key})
    for style in STYLES:
        used = set()
        for low,high in STEPS:
            candidates = []
            for source in sources:
                if source in used:
                    continue
                a,b = (by_key[source,style,tag] for tag in (low,high))
                conflict = float(b['dino_mix'])>float(a['dino_mix']) and float(b['nr_r03_target_style_score'])<float(a['nr_r03_target_style_score'])
                candidates.append((conflict,a,b))
            rng.shuffle(candidates)
            if low=='R015':
                candidates.sort(key=lambda row: not row[0])
            for conflict,a,b in candidates[:2]:
                used.add(a['source'])
                draw.append((style,low[1:]+'-'+high[1:],conflict,a,b))
    rng.shuffle(draw)
    # Exactly half show the higher rate on each side; which pairs do so is randomized.
    flips=[True]*30+[False]*30
    rng.shuffle(flips)
    return [(s,t,c,b,a) if flip else (s,t,c,a,b) for (s,t,c,a,b),flip in zip(draw,flips)]


def build(args):
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    with args.metrics.open(encoding='utf-8-sig',newline='') as f:
        draw=sample(list(csv.DictReader(f)))
    audit_id=hashlib.sha256(repr([(a['image_sha256'],b['image_sha256']) for _,_,_,a,b in draw]).encode()).hexdigest()[:20]
    pairs,key,manifest=[],[],{}
    def asset(row,field):
        digest=row[field+'_sha256']
        name=hashlib.sha256(('blind-audit-1|'+digest).encode()).hexdigest()[:24]+'.png'
        if digest not in manifest:
            unified=('references/'+row['source'] if field=='reference' else 'targets/'+row['id'])+'.png'
            manifest[digest]=dict(path='media/'+name,unified=unified,archive=row[field],asset_set=row['asset_set'],sha256=digest)
        return 'media/'+name
    for idx,(style,transition,conflict,a,b) in enumerate(draw,1):
        pid='P'+str(idx).zfill(3)
        if a['reference_sha256']!=b['reference_sha256']:
            raise ValueError('Source hash differs')
        ref=asset(a,'reference')
        pairs.append(dict(pair_id=pid,style=style,reference=ref,A=asset(a,'image'),B=asset(b,'image')))
        k=dict(audit_id=audit_id,pair_id=pid,source=a['source'],style=style,transition=transition,conflict=int(conflict),reference_sha256=a['reference_sha256'])
        for side,row in [('A',a),('B',b)]:
            k.update({side+'_'+metric:row[col] for metric,col in SCORES.items()})
            k.update({side+'_tag':row['tag'],side+'_sha256':row['image_sha256']})
        key.append(k)
    plan=out/'audit_asset_manifest.json'
    plan.write_text(json.dumps(list(manifest.values()),indent=2),encoding='utf-8')
    if args.plan_only:
        return
    public=out/'public'
    media=public/'media'
    media.mkdir(parents=True,exist_ok=True)
    for item in manifest.values():
        dest=public/item['path']
        if dest.is_file() and sha(dest)==item['sha256']:
            continue
        candidates=[]
        if args.unified:
            candidates.append(args.unified/item['unified'])
        for root in args.assets:
            candidates.append(root/item['archive'])
        src=next((p for p in candidates if p.is_file() and sha(p)==item['sha256']),None)
        if not src:
            raise ValueError('Missing verified image '+item['unified'])
        shutil.copyfile(src,dest)
    blind=dict(audit_id=audit_id,pairs=pairs)
    payload=json.dumps(blind,ensure_ascii=False,separators=(',',':'))
    html=Path(__file__).with_name('audit_template.html').read_text(encoding='utf-8').replace('__PAYLOAD__',payload)
    forbidden=re.compile(r'bpp|R(?:015|020|035|055|080|120|160|220)|dino|nr_r03|fr_r03|conflict',re.I)
    if forbidden.search(payload+html) or len({tuple(sorted((k['A_sha256'],k['B_sha256']))) for k in key})!=60:
        raise ValueError('Blindness or pair-uniqueness check failed')
    assert Counter(k['style'] for k in key)==dict.fromkeys(STYLES,6)
    assert len(set((r['style'],r['source']) for r in key))==60
    (public/'human_rate_audit_app.html').write_text(html,encoding='utf-8')
    # Also produce a portable, genuinely single-file copy (no CSS, JS or media dependencies).
    # Escaping chance text matches in encoded bytes keeps text-only leakage audits reproducible.
    def encoded(item):
        ascii_data=base64.b64encode((public/item['path']).read_bytes()).decode('ascii')
        return forbidden.sub(lambda m: '\\u%04x'%ord(m[0][0])+m[0][1:],ascii_data)
    with (out/'human_rate_audit_app.html').open('w',encoding='utf-8') as page:
        prefix,suffix=html.split('const data=',1)
        page.write(prefix+'const embedded={')
        for i,item in enumerate(manifest.values()):
            if i:
                page.write(',')
            page.write(json.dumps(item['path'])+':"data:image/png;base64,'+encoded(item)+'"')
        page.write('};const data='+suffix.replace('.src=p.reference','.src=embedded[p.reference]').replace('.src=p.A','.src=embedded[p.A]').replace('.src=p.B','.src=embedded[p.B]'))
    (out/'human_rate_audit_pairs_blind.json').write_text(payload.replace('"media/','"public/media/'),encoding='utf-8')
    with (out/'human_rate_audit_pairs_key.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(key[0]));writer.writeheader();writer.writerows(key)
    print(json.dumps(dict(pairs=len(key),unique_files=len(manifest),conflicts=sum(r['conflict'] for r in key),audit_id=audit_id)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--unified',type=Path)
    parser.add_argument('--assets',nargs='*',default=[],type=Path)
    parser.add_argument('--plan-only',action='store_true')
    build(parser.parse_args())