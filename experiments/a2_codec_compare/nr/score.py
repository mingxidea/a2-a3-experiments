"""Measure the nearest real codec operating points with the frozen A2 NR scorers."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
METRICS = ('liqe', 'qualiclip', 'qrealign')
FROZEN = ROOT / 'results/A2'
SOURCES = {'kodim03','kodim13','kodim23'}
STYLES = {'Line','Pop_Art','Pixel'}

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_result(rows):
    dest = HERE / 'scores.csv'
    tmp = dest.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['sha256','image','evaluation',*METRICS])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, dest)

def selected(target):
    paths = {}
    def add(p):
        p = (ROOT / p).resolve()
        paths[digest(p)] = p.relative_to(ROOT).as_posix()
    for directory in ('vvc','compressai_run'):
        summary = HERE.parent / directory / 'scores.csv'
        if not summary.exists():
            continue
        cells = {}
        for r in read_csv(summary):
            cells.setdefault((r['source'],r['style']),[]).append(r)
        for key, levels in cells.items():
            if key not in target:
                continue
            for arm in ('installed_bpp','first_use_bpp'):
                chosen = min(levels,key=lambda x: (abs(float(x['bpp'])-float(target[key][arm])),float(x['bpp'])))
                add(chosen['image'])
    return paths

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metric',choices=[*METRICS,'collect'],default='collect')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    target = {(r['source'],r['style']):r for r in read_csv(FROZEN/'per-image.csv')
              if r['source'] in SOURCES and r['style'] in STYLES}
    assert len(target)==9
    paths=selected(target)
    frozen={}
    for (src,style),r in target.items():
        path=FROZEN/'outputs'/src/(style+'.png')
        assert digest(path)==r['output_sha256']
        frozen[r['output_sha256']]=dict(sha256=r['output_sha256'],image=path.relative_to(ROOT).as_posix(),
            evaluation='frozen_A2_hash_verified',**{k:float(r[k]) for k in METRICS})
    if args.smoke:
        image=next(iter(frozen.values()))
        paths={image['sha256']:image['image']}
    if args.metric=='collect':
        result=list(frozen.values())
        caches={k:load_cache(k) for k in METRICS}
        for sha,path in sorted(paths.items()):
            if sha not in frozen and all(sha in caches[k] for k in METRICS):
                result.append(dict(sha256=sha,image=path,evaluation='measured',**{k:caches[k][sha] for k in METRICS}))
        write_result(result)
        receipt_path = HERE / 'provenance.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_bytes())
            receipt['score_csv_sha256'] = digest(HERE / 'scores.csv')
            receipt['verified_unique_decoded_sha256'] = len(result)
            receipt['selected_per_method'] = {
                'A2': len(frozen),
                'VVC': sum('/vvc/' in row['image'] for row in result),
                'CompressAI': sum('/compressai_run/' in row['image'] for row in result),
            }
            receipt_path.write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
        print('NR rows:',len(result),'; selected codec images:',len(paths),flush=True)
        return
    metric=args.metric
    cache=load_cache(metric)
    todo=[(sha,p) for sha,p in paths.items() if sha not in cache]
    if not todo:
        return
    from experiments.codec_demo.evaluate import scorer
    model=scorer(metric)
    for sha,p in todo:
        value=float(model(ROOT/p)[metric])
        assert math.isfinite(value)
        cache[sha]=value
        path=HERE/(metric+'.json')
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(cache,indent=2),encoding='utf-8')
        tmp.replace(path)
        if args.smoke:
            print(metric,'smoke',value,'frozen',frozen[sha][metric],flush=True)
    print(metric,'scored',len(todo),'images',flush=True)

def load_cache(metric):
    path=HERE/(metric+'.json')
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

if __name__=='__main__':
    main()
