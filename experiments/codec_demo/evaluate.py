"""Evaluate frozen editions and independently decoded codec candidates."""
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(os.environ.get('CODEC_PROJECT_ROOT',Path(__file__).resolve().parents[2]))
OUT = ROOT / 'results/codec-demo'
MODELS = ROOT / 'work/kodak-nr'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('USE_TF', '0')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csvrows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def inventory():
    rows = []
    def add(group, key, image, ref, **extra):
        rows.append(dict(group=group, key=key, image=image.relative_to(ROOT).as_posix(),
                         reference=ref.relative_to(ROOT).as_posix(), sha256=digest(image), **extra))
    a = ROOT / 'experiments/kodak_style_routes/full24/report'
    for r in csvrows(a/'metrics.csv'):
        add('A1', r['source']+'--'+r['style'], (a/r['output']).resolve(), (a/r['original']).resolve())
        assert rows[-1]['sha256'] == r['output_sha256']
    b = ROOT/'deliverables/B1'
    for r in csvrows(b/'gallery/selected_metrics.csv'):
        key = '-'.join(r[x] for x in ('photo','donor','route'))
        add('B1', key, b/'gallery/selected'/(key+'.png'),
            b/'cloud-storage/vaa-routes-all/six-faces/inputs'/(r['photo']+'.JPG'))
    assert len(rows) == 546
    for r in csvrows(ROOT/'results/omni22/kodak24-vaaf/by-image.csv'):
        add('Kodak', r['source_id'], ROOT/r['neutral_path'], ROOT/r['original_path'], bpp=float(r['bpp']))
        assert rows[-1]['sha256'] == r['neutral_sha256']
    return rows


def loader(name):
    spec = importlib.util.spec_from_file_location(name, MODELS/name/'score.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scorer(name):
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    if name == 'qrealign':
        sys.path.insert(0, str(MODELS/name/'packages'))
        model = loader(name).Scorer(device)
        return lambda p: dict(zip(('qrealign','p_bad','p_poor','p_fair','p_good','p_excellent'), model.score([p])[0]))
    if name == 'qualiclip':
        mod = loader(name)
        model = mod.load_model(device)
        def score(p):
            with Image.open(p) as im, torch.inference_mode(), torch.amp.autocast(device.type, enabled=device.type=='cuda'):
                tensor = mod.NORMALIZE(mod.ToTensor()(im.convert('RGB'))).unsqueeze(0).to(device)
                return {name: model(tensor).item()}
        return score
    sys.path.insert(0, str(MODELS/'liqe/vendor'))
    os.environ['TORCH_HOME'] = str(MODELS/'liqe/torch')
    import pyiqa
    metric = pyiqa.create_metric('liqe', device=device, pretrained_model_path=str(MODELS/'liqe/weights/liqe_koniq.pt'))
    return lambda p: {name: metric(str(p)).item()}


def pixels(row):
    from skimage.metrics import structural_similarity
    with Image.open(ROOT/row['image']) as im, Image.open(ROOT/row['reference']) as ref:
        target = np.array(im.convert('RGB'))
        oriented = ref.transpose(Image.Transpose.ROTATE_90) if row['group']=='B1' and ref.filename.endswith('7748.JPG') else ImageOps.exif_transpose(ref)
        baseline = np.array(oriented.convert('RGB').resize(im.size, Image.Resampling.BICUBIC))
    mse = np.mean((target.astype(float)-baseline)**2)
    return dict(psnr_db=10*math.log10(255**2/mse) if mse else 'inf',
                ssim=structural_similarity(target,baseline,data_range=255,channel_axis=-1,gaussian_weights=True,use_sample_covariance=False))


def main():
    method = sys.argv[1]
    rows = inventory()
    extra = OUT/'decoded-manifest.json'
    if extra.exists():
        rows.extend(json.loads(extra.read_text(encoding='utf8')))
    dest = OUT/(method+'.json')
    scores = json.loads(dest.read_bytes()) if dest.exists() else {}
    run = None if method=='fr' else scorer(method)
    for i,r in enumerate(rows):
        key = r['group']+'/'+r['key']+'/'+r['sha256']
        if key in scores:
            continue
        values = pixels(r) if run is None else run(ROOT/r['image'])
        assert all(math.isfinite(float(v)) or v=='inf' for v in values.values())
        scores[key] = values
        if (i+1)%24==0 or i+1==len(rows):
            tmp = dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(scores),encoding='utf8')
            tmp.replace(dest)
            print(method, i+1, flush=True)
    if method=='fr':
        (OUT/'inventory.json').write_text(json.dumps(rows,indent=1),encoding='utf8')


if __name__=='__main__':
    main()
