"""Read-only verification of the development viewer against the public scoring table."""
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
import struct

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = Image = None

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
ARMS = {'S0': 'S0', 'E3': 'E3', 'Repair': 'late125', 'Start': 'start080'}
SOURCES = ('kodim03', 'kodim13', 'kodim23')
RATES = ('R120', 'R220')
STYLES = ('Oil_Painting', 'Vector', 'Origami', 'Rick_Morty')
KEYS = set(product(SOURCES, RATES, STYLES))
SCORES_SHA256 = '5df5b71d1c0bf2cec8633231e05f319a00c6ae4b0b6140ac3de91a0a839ebd7a'


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def key(row):
    return row['source'], row['tag'], row['style']


def unique(pairs):
    obj = dict(pairs)
    check(len(pairs) == len(obj), 'duplicate JSON key')
    return obj


def number(value, expected, label):
    check(type(value) in (int, float) and math.isfinite(value) and value == float(expected), label)


def main():
    text = (ROOT.parent / 'development/scores.csv').read_text(encoding='utf-8')
    check(sha256(text.encode()).hexdigest() == SCORES_SHA256, 'scores.csv checksum')
    scores = {}
    for r in csv.DictReader(StringIO(text)):
        if key(r) in KEYS and r['arm'] in (*ARMS.values(), 'Early'):
            idx = key(r), r['arm']
            check(idx not in scores, idx)
            scores[idx] = r
    check(len(scores) == 120, '96 images and 24 Early comparisons required')

    # Read JSON as data. Never execute JavaScript.
    js = (DATA / 'panel.js').read_text(encoding='utf-8').strip()
    prefix = 'window.PANEL='
    check(js.startswith(prefix) and js.endswith(';'), 'unexpected panel.js format')
    panel = json.loads(js[len(prefix):-1], object_pairs_hook=unique)
    check(len(panel) == 24 and {key(r) for r in panel} == KEYS, 'incomplete or duplicate panel')
    files = {s + '.png' for s in SOURCES}
    files.update('-'.join((*k, arm)) + '.png' for k in KEYS for arm in ARMS)
    check({p.name for p in DATA.glob('*.png')} == files, 'expected 99 PNG files')
    hashes, sizes = {}, {}
    for name in files:
        raw = (DATA / name).read_bytes()
        check(raw.startswith(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'), name)
        sizes[name] = struct.unpack('>II', raw[16:24])
        check(sizes[name] in ((768, 512), (512, 768)), name)
        hashes[name] = sha256(raw).hexdigest()

    def pixels(name):
        with Image.open(DATA / name) as im:
            check(im.mode == 'RGB', name)
            return np.asarray(im, dtype=np.float64)

    errors = []
    refs = {s: pixels(s + '.png') for s in SOURCES} if np is not None else {}
    for item in panel:
        k = key(item)
        ref = k[0] + '.png'
        early = scores[k, 'Early']
        number(item['earlyPSNR'], early['psnr_db'], (k, 'Early'))
        check(item['scores'].keys() == ARMS.keys(), k)
        for arm in (*ARMS, 'Early'):
            row = scores[k, ARMS.get(arm, 'Early')]
            check(row['reference_sha256'] == hashes[ref], (k, arm, 'reference'))
            for field in ('input_sha256', 'first_use_sha256'):
                check(row[field] == early[field], (k, arm, field))
            number(item['installed'], row['installed_bpp'], (k, arm, 'installed'))
            number(item['first'], row['first_use_bpp'], (k, arm, 'first'))
            if arm == 'Early':
                continue
            data = item['scores'][arm]
            name = '-'.join((*k, arm)) + '.png'
            check(data['file'] == name and hashes[name] == row['image_sha256'], name)
            check(sizes[ref] == sizes[name], name)
            for field, col in [('csd', 'csd_top1'), ('psnr', 'psnr_db'), ('r03', 'nr_r03_target_style_score')]:
                number(data[field], row[col], (name, field))
            if np is not None:
                mse = np.mean((refs[k[0]] - pixels(name)) ** 2)
                err = abs(10 * math.log10(255**2 / mse) - float(row['psnr_db']))
                check(err < 1e-9, (name, 'PSNR', err))
                errors.append(err)
    print('核验通过。24 格、3 张参考图和 96 张输出图，四臂分数、图像哈希、码包对应关系、两种 bpp 与 Early PSNR 一致。')
    if np is None:
        print('未复算像素级 PSNR。需要同时安装 Pillow 和 NumPy。')
    else:
        print(f'逐像素复算 {len(errors)} 张输出，PSNR 最大绝对误差 {max(errors):.3g} dB。')


if __name__ == '__main__':
    main()
