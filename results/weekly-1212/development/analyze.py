"""Recompute both single-factor comparisons and the frozen start080 screen."""
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
from math import isfinite
from pathlib import Path
import re
from statistics import mean

OUT = Path(__file__).resolve().parent
PLAN = '406f032087e2f74088c9e2ee244f5a1c6b8810b493d034b597bcc7507db70930'
SCORES = '5df5b71d1c0bf2cec8633231e05f319a00c6ae4b0b6140ac3de91a0a839ebd7a'
REFERENCES = ('E3', 'S0', 'Early', 'E1')
SOURCES = ('kodim03', 'kodim13', 'kodim23')
RATES = ('R120', 'R220')
STYLES = ('Oil_Painting', 'Vector', 'Origami', 'Rick_Morty')
KEYS = set(product(SOURCES, RATES, STYLES))
GROUPS = {'R120': RATES[:1], 'R220': RATES[1:], 'both': RATES}
SCOPES = {'all': SOURCES, **{s: (s,) for s in SOURCES},
          **{'omit_' + s: tuple(x for x in SOURCES if x != s) for s in SOURCES}}
METRICS = dict(R03='nr_r03_target_style_score', CSD='csd_top1', PSNR='psnr_db',
               DINO='dino_mix', LPIPS='lpips_cpu', TOPIQ='official_topiq_nr_cpu', LIQE='liqe_cpu')
FLOORS = dict(R03=-.02, CSD=-.03, TOPIQ=-.02, LIQE=-.15)


def require(ok, context):
    if not ok:
        raise ValueError(context)


def load():
    # Normalize line endings so that CRLF checkouts can use the same two pins.
    def pinned(name, digest):
        text = (OUT / name).read_text(encoding='utf-8')
        require(sha256(text.encode()).hexdigest() == digest, name + ' checksum mismatch')
        return text

    pinned('PLAN.md', PLAN)
    low = ('R_text', 'R015', 'R055')
    extra = ('R160',)
    expected = {'S0': low + RATES + extra, 'Early': low + RATES, 'E1': low + RATES,
                'E3': low + RATES + extra, 'late125': RATES + extra, 'start080': RATES}
    data = {a: {} for a in expected}
    for r in csv.DictReader(StringIO(pinned('scores.csv', SCORES))):
        arm = r['arm']
        k = r['source'], r['tag'], r['style']
        require(k not in data[arm], (arm, k))
        require(all(isfinite(float(r[f])) for f in METRICS.values()), (arm, k))
        require(float(r['csd_top1']) in (0, 1), (arm, k))
        data[arm][k] = r
    for arm, tags in expected.items():
        require(data[arm].keys() == set(product(SOURCES, tags, STYLES)), arm)
        for k, row in data[arm].items():
            base = data['E3'][k]
            require(re.fullmatch('[a-f0-9]{64}', row['image_sha256']), (arm, k))
            fields = ['reference_sha256']
            if arm != 'S0' or k[1] not in low:
                fields += ['input_sha256', 'first_use_sha256']
            for f in fields:
                require(re.fullmatch('[a-f0-9]{64}', row[f]) and row[f] == base[f], (arm, k, f))
            for f in ('installed_bpp', 'first_use_bpp'):
                require(abs(float(row[f]) - float(base[f])) < 1e-12, (arm, k, f))
    return data


def compare(candidate, tables):
    cells, stats = [], {}
    for name, base in tables.items():
        for k in sorted(KEYS):
            s, tag, y = k
            r, b = candidate[k], base[k]
            cells.append(dict(ref=name, source=s, tag=tag, style=y,
                              installed_bpp=r['installed_bpp'], first_use_bpp=r['first_use_bpp'],
                              ref_hit=int(float(b['csd_top1'])), hit=int(float(r['csd_top1'])),
                              **{m: float(r[f]) - float(b[f]) for m, f in METRICS.items()}))
        for tag, tags in GROUPS.items():
            for scope, sources in SCOPES.items():
                selected = [c for c in cells if c['ref'] == name and c['tag'] in tags and c['source'] in sources]
                require(len(selected) == len(tags)*len(sources)*4, (name, tag, scope))
                # First average within each source, then weight the sources equally.
                diff = {m: mean(mean(c[m] for c in selected if c['source'] == s) for s in sources)
                        for m in METRICS}
                stats[name, tag, scope] = dict(ref=name, tag=tag, scope=scope, n=len(selected),
                    ref_hits=sum(c['ref_hit'] for c in selected), hits=sum(c['hit'] for c in selected),
                    gains=sum(c['CSD'] > 0 for c in selected), losses=sum(c['CSD'] < 0 for c in selected),
                    R03_up=sum(c['R03'] > 0 for c in selected), **diff)
    return cells, stats


def screen(stats):
    tests = []
    def test(section, label, value, op, threshold):
        ok = value > threshold if op == '>' else value >= threshold
        tests.append(dict(section=section, criterion=label, value=value, op=op, limit=threshold, passed=ok))
    m = stats['E3', 'both', 'all']
    test('main', '两档 R03 对 E3', m['R03'], '>', 0)
    test('main', '两档 CSD 净命中数对 E3', m['hits'] - m['ref_hits'], '>=', 0)
    for tag in RATES:
        test('main', tag + ' PSNR 对 Early', stats['Early', tag, 'all']['PSNR'], '>', 0)
    positives = sum(stats['Early', 'R220', s]['PSNR'] > 0 for s in SOURCES)
    test('main', 'R220 PSNR 对 Early 为正的源数', positives, '>=', 2)
    for s in SOURCES:
        test('main', f'R220 去掉 {s[-2:]} 后 PSNR 对 Early',
             stats['Early', 'R220', 'omit_' + s]['PSNR'], '>', 0)
    for tag in RATES:
        for m in ('R03', 'CSD'):
            test('per_rate', f'{tag} {m} 对 S0', stats['S0', tag, 'all'][m], '>=', FLOORS[m])
    for m, floor in FLOORS.items():
        test('mean', f'两档 {m} 对 S0', stats['S0', 'both', 'all'][m], '>=', floor)
    return tests


def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    data = load()
    tables = {a: data[a] for a in REFERENCES}
    cells, stats = compare(data['start080'], tables)
    tests = screen(stats)
    print('起始 0.80 的预定检查')
    for t in tests:
        print(t['criterion'], format(t['value'], '.8g'), t['op'], t['limit'],
              '满足' if t['passed'] else '未满足')
    print('原五档 CSD 命中数')
    for a in REFERENCES:
        hits = sum(int(float(data[a][k]['csd_top1'])) for k in data['E1'])
        print(a, hits, '/ 60')

    rows = []
    print('相对 E3 的变化，依次为 R03、PSNR、CSD 命中数和 R03 上升格数')
    for arm in ('start080', 'late125', 'E1'):
        if arm == 'start080':
            differences, summaries = cells, stats
        else:
            differences, summaries = compare(data[arm], {k: v for k, v in tables.items() if k != arm})
        rows.extend(dict(arm=arm, **r) for r in summaries.values())
        for tag in GROUPS:
            r = summaries['E3', tag, 'all']
            print(arm, tag, f"{r['R03']:+.6f}", f"{r['PSNR']:+.6f}",
                  f"{r['ref_hits']}→{r['hits']}", r['R03_up'])
        for c in differences:
            if c['ref'] == 'E3' and c['CSD']:
                print('翻转', c['source'], c['tag'], c['style'], c['ref_hit'], '→', c['hit'])

    # R160 is a diagnostic for late125 only. It never enters the two-rate screen.
    keys = [k for k in data['late125'] if k[1] == 'R160']
    new, base = data['late125'], data['E3']
    print('补充 R160 末段 1.25 对 E3')
    for m in ('R03', 'PSNR', 'CSD'):
        f = METRICS[m]
        a, b = ([float(panel[k][f]) for k in keys] for panel in (new, base))
        if m == 'CSD':
            print(m, int(sum(b)), '→', int(sum(a)), '翻转', sum(x != y for x, y in zip(a, b)))
        else:
            print(m, f"{mean(a) - mean(b):+.6f}")
    write('checks.csv', tests)
    write('effects.csv', rows)


if __name__ == '__main__':
    main()
