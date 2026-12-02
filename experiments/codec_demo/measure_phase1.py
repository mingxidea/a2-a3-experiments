"""Verify phase-one streams and evaluate each NR model in its own interpreter."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / 'results/A2'
BASE = ROOT / 'results/A2-codec-demo/baselines'
OUT = BASE.parent / 'phase1'
CACHE = OUT / 'nr_cache'
SOURCES = ('kodim03', 'kodim13', 'kodim23')
STYLES = ('Pixel', 'Origami', 'Fabric', 'Paper_Cutting')
METHODS = ('liqe', 'qualiclip', 'qrealign')
FIELDS = ('track codec rel_id setting bitstream_bytes bpp psnr ssim liqe qualiclip qrealign source_path decoded_path '
          'sha256 bitstream_path bitstream_sha256 width height style csd target_rank rate_basis lpips dists').split()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def inventory():
    result = []
    for row in rows(FROZEN / 'per-image.csv'):
        src, style = row['source'], row['style']
        if src not in SOURCES or style not in STYLES:
            continue
        result.append(dict(track='A2', codec='A2', rel_id=f'{src}/{style}', setting='installed', style=style,
            source_path=f'experiments/kodak_style_routes/full24/input/sources/{src}.png',
            decoded_path=f'results/A2/outputs/{src}/{style}.png', sha256=row['output_sha256'],
            bitstream_path=f'results/A2/streams/{src}/{style}.installed.bin', bitstream_bytes=row['installed_bytes'],
            bpp=row['installed_bpp'], psnr=row['psnr_db'], rate_basis='single_request_installed',
            **{k:row[k] for k in ('ssim','csd','target_rank',*METHODS)}))
    assert len(result) == 12
    for path in (BASE / 'vvc_vtm_a_yuv444.csv', BASE / 'compressai_A_mse.csv'):
        if not path.exists():
            continue
        for row in rows(path):
            if row.get('track') == 'A' and row.get('rel_id') in SOURCES:
                result.append(dict(row, rate_basis='one_encoded_photo'))
    supplement = BASE / 'fr_supplement_A.csv'
    if supplement.exists():
        lookup = {(r['codec'],r['rel_id'],r['setting']):r for r in rows(supplement)}
        for r in result:
            extra = lookup.get((r['codec'],r['rel_id'],r['setting']))
            if extra:
                assert extra['sha256']==r['sha256'] and extra['source_sha256']==r['source_sha256']
                for metric in ('lpips','dists'):
                    value=float(extra[metric])
                    assert math.isfinite(value)
                    r[metric]=value
    keys = set()
    for row in result:
        key = tuple(row[k] for k in ('track','codec','rel_id','setting'))
        if key in keys:
            raise ValueError(f'Duplicate {key}')
        keys.add(key)
        stream = ROOT / row['bitstream_path']
        img = ROOT / row['decoded_path']
        with Image.open(img) as decoded, Image.open(ROOT / row['source_path']) as ref:
            w,h = decoded.size
            assert ref.size == (w,h)
        size = stream.stat().st_size
        assert size > 0 and size == int(row['bitstream_bytes'])
        assert abs(size*8/(w*h)-float(row['bpp'])) < 1e-6
        assert sha(img) == row['sha256']
        if row.get('bitstream_sha256'):
            assert sha(stream) == row['bitstream_sha256']
        row.update(width=w, height=h, bitstream_sha256=sha(stream))
    return result


def score(method):
    sys.path.insert(0,str(ROOT))
    from experiments.codec_demo.evaluate import scorer
    path = CACHE / (method+'.json')
    cache = json.loads(path.read_bytes()) if path.exists() else {}
    model = None
    total = 0
    for row in inventory():
        key = row['sha256']
        if key in cache:
            continue
        model = model or scorer(method)
        value = float(model(ROOT / row['decoded_path'])[method])
        if not math.isfinite(value):
            raise ValueError(f'{method} {key} {value}')
        if row['track']=='A2' and abs(float(row[method])-value)>0.02:
            raise ValueError(f'Frozen control mismatch {method} {key}: {value} vs {row[method]}')
        cache[key] = value
        total += 1
        save(path,cache)
    print(method,os.getpid(),total,flush=True)
    if total:
        with (CACHE/'runs.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(method=method,pid=os.getpid(),new_images=total,cache_size=len(cache)))+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['snapshot','verify','collect', 'run',*METHODS])
    action=parser.parse_args().action
    CACHE.mkdir(parents=True,exist_ok=True)
    if action in ('snapshot','verify'):
        frozen = {p.relative_to(FROZEN).as_posix(): sha(p) for p in FROZEN.rglob('*') if p.is_file()}
        path=OUT/'frozen-sha256.json'
        if action=='verify' or path.exists():
            assert frozen == json.loads(path.read_bytes()), 'Frozen A2 tree changed'
        else:
            save(path,frozen)
        print('Verified frozen files',len(frozen))
        return
    if action in METHODS:
        score(action)
        return
    if action=='run':
        for method in METHODS:
            subprocess.run([sys.executable,__file__,method],check=True)
    result = inventory()
    for method in METHODS:
        path=CACHE/(method+'.json')
        cache=json.loads(path.read_bytes()) if path.exists() else {}
        for row in result:
            if row['track']=='A':
                row[method]=cache.get(row['sha256'],'')
                if action=='run' and not math.isfinite(float(row[method])):
                    raise ValueError(f'Missing {method} {row["sha256"]}')
    tmp=OUT/'measurements.csv.tmp'
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result)
    tmp.replace(OUT/'measurements.csv')
    print('Verified rows',len(result))

if __name__=='__main__':
    main()


