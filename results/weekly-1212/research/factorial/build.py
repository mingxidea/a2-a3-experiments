"""Build or check the fixed-style 2 x 2 design. No model calls or new scores."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
from math import isfinite
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SCORES = HERE.parents[1] / 'development/scores.csv'
SCORES_SHA = '5df5b71d1c0bf2cec8633231e05f319a00c6ae4b0b6140ac3de91a0a839ebd7a'
SOURCES = ('kodim03', 'kodim13', 'kodim23')
RATES = ('R120', 'R220')
STYLES = ('Oil_Painting', 'Vector', 'Origami', 'Rick_Morty')
BLOCKS = tuple(product(SOURCES, RATES, STYLES))
LEVELS = tuple(product((0, 1), repeat=2))
CONTENT = (('1.50', '0.80'), ('1.45', '0.85'))
ALPHA = (('0.80', '0.65'), ('0.78', '0.65'))
NAMES = {(0, 0): 'start080', (1, 1): 'E1', (1, 0): 'C1_A0', (0, 1): 'C0_A1'}
EXISTING = ('start080', 'E1')
HASHES = ('reference_sha256', 'input_sha256', 'first_use_sha256')
RATES_BPP = ('installed_bpp', 'first_use_bpp')


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load_controls():
    text = SCORES.read_text(encoding='utf-8')
    require(sha256(text.encode()).hexdigest() == SCORES_SHA, 'Unexpected scores.csv')
    controls = {}
    for r in csv.DictReader(StringIO(text)):
        if r['arm'] not in EXISTING or r['tag'] not in RATES:
            continue
        block = (r['source'], r['tag'], r['style'])
        key = (block, r['arm'])
        require(key not in controls, ('duplicate', key))
        for field in (*HASHES, 'image_sha256'):
            require(re.fullmatch('[0-9a-f]{64}', r[field]), (key, field))
        for field in RATES_BPP:
            bpp = float(r[field])
            require(isfinite(bpp) and bpp > 0 and
                    abs(round(bpp * 49152) / 49152 - bpp) < 1e-12, (key, field))
        controls[key] = r
    require(controls.keys() == set(product(BLOCKS, EXISTING)), 'Expected 24 pairs')
    for b in BLOCKS:
        u, v = (controls[b, name] for name in EXISTING)
        for f in HASHES:
            require(u[f] == v[f], (b, f))
        for f in RATES_BPP:
            require(abs(float(u[f]) - float(v[f])) < 1e-12, (b, f))
    return controls


def build():
    controls = load_controls()
    rows = []
    for i, b in enumerate(BLOCKS):
        s, rate, style = b
        baseline = controls[b, 'start080']
        # Alternate which missing arm runs first, balanced within each source/rate.
        order = ((1, 0), (0, 1)) if i % 2 == 0 else ((0, 1), (1, 0))
        for c, a in LEVELS:
            name = NAMES[c, a]
            old = controls.get((b, name))
            rows.append(dict(
                source=s, tag=rate, style=style, arm=name, cell=f'Y{c}{a}',
                action='verify_existing' if old else 'render_pending',
                render_order='' if old else 2*i + order.index((c, a)) + 1,
                content_start=CONTENT[c][0], content_end=CONTENT[c][1],
                alpha_start=ALPHA[a][0], alpha_end=ALPHA[a][1],
                style_start='0.80', style_end='1.15',
                transition_start='0.20', transition_end='0.70', neutral_steps=0, gamma=1,
                denoise_steps=30, cfg=4, seed=42, native_cfg=1, native_sigmas=1,
                **{f: baseline[f] for f in HASHES + RATES_BPP},
                existing_image_sha256=old['image_sha256'] if old else ''))
    expected = {(b, f'Y{c}{a}') for b in BLOCKS for c, a in LEVELS}
    actual = {((r['source'], r['tag'], r['style']), r['cell']) for r in rows}
    require(len(rows) == 96 and actual == expected, 'Incomplete factorial')
    pending = [r for r in rows if r['action'] == 'render_pending']
    require(sorted(r['render_order'] for r in pending) == list(range(1, 49)), 'Run order')
    for source, tag in product(SOURCES, RATES):
        first = [r['arm'] for r in pending if r['source'] == source and
                 r['tag'] == tag and r['render_order'] % 2]
        require(first.count('C1_A0') == first.count('C0_A1') == 2, 'Unbalanced order')
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare against plan.csv without writing')
    args = parser.parse_args()
    output = HERE / 'plan.csv'
    text = build()
    if args.check:
        require(output.read_text(encoding='utf-8') == text, 'plan.csv differs from expected design')
    else:
        output.write_bytes(text.encode())
    print('24 个配对区组，96 行。48 行历史输出待确认复用，48 行新输出待渲染。未运行模型。')


if __name__ == '__main__':
    main()
