"""Publish the Phase 1 actual-bitstream comparison as a standalone HTML file."""

import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parents[2]
A2 = ROOT / 'results/A2'
OUT = ROOT / 'results/A2-codec-demo/phase1'
TEMPLATE = Path(__file__).with_name('phase1_gallery.html')
SOURCES = ('kodim23', 'kodim13', 'kodim03')
STYLES = {'Pixel': 'Pixel', 'Origami': 'Origami', 'Fabric': 'Fabric', 'Paper_Cutting': 'Paper Cutting'}
CODECS = {
    'vtm_yuv444': {'label': 'VVC (VTM)', 'detail': 'All-Intra · YUV 4:4:4', 'color': '#1b6e86'},
    'mbt2018': {'label': 'CompressAI', 'detail': 'mbt2018 · MSE', 'color': '#98570b'},
    'cheng2020-anchor': {'label': 'CompressAI', 'detail': 'cheng2020-anchor · MSE', 'color': '#5a6b29'},
}
OPERATING_POINTS = {
    'OP-High': {'target_bpp': 0.675156, 'label': '单图单风格', 'approximate': '0.68',
                'basis': '预装风格，单次请求'},
    'OP-Mid': {'target_bpp': 0.121437, 'label': '22 风格空库摊销', 'approximate': '0.12',
               'basis': '单张原图连切 22 风格，首次传风格库'},
    'OP-Low': {'target_bpp': 0.030805, 'label': '多风格缓存摊销', 'approximate': '0.03',
               'basis': '预装风格库，24 张原图 × 22 风格，按 528 张输出摊销'},
}
METRICS = ('psnr', 'ssim', 'liqe', 'qualiclip', 'qrealign', 'lpips', 'dists')


def csvrows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def metric_values(row):
    values = {}
    for metric in METRICS:
        value = row.get(metric, '') or (row.get('psnr_db', '') if metric == 'psnr' else '')
        if not value:
            continue
        number = float(value)
        if math.isfinite(number):
            values[metric] = number
        elif metric == 'psnr' and number == math.inf:
            values[metric] = 'inf'
    return values


def point_matches(points):
    matches = {}
    for key, op in OPERATING_POINTS.items():
        if not points:
            matches[key] = None
            continue
        target = op['target_bpp']
        point = min(points, key=lambda row: abs(row['bpp'] - target))
        delta = point['bpp'] - target
        matches[key] = {'point': point, 'delta_bpp': delta, 'relative_delta': delta / target,
                        'outside_measured_range': target < points[0]['bpp'] or target > points[-1]['bpp']}
    return matches


def a2_points(row, session, cached, empty):
    return {
        'OP-High': {'bpp': float(row['installed_bpp']), 'bitstream_bytes': int(row['installed_bytes']),
                    'outputs': 1, 'alternative_bpp': float(row['first_use_bpp']),
                    'alternative_label': '首次含风格包'},
        'OP-Mid': {'bpp': float(session['first_use_22_bpp_per_output']),
                   'bitstream_bytes': int(session['first_use_22_bytes']), 'outputs': 22},
        'OP-Low': {'bpp': float(cached['bpp_per_output_pixel']), 'bitstream_bytes': int(cached['bytes']),
                   'outputs': int(cached['outputs']), 'alternative_bpp': float(empty['bpp_per_output_pixel']),
                   'alternative_label': '528 张输出空库摊销'},
    }


def publish():
    if not (OUT / 'measurements.csv').is_file():
        raise FileNotFoundError(OUT / 'measurements.csv')
    measurements = csvrows(OUT / 'measurements.csv')
    a2 = {(row['source'], row['style']): row for row in csvrows(A2 / 'per-image.csv')}
    sessions = {row['source']: row for row in csvrows(A2 / 'sessions.csv')}
    batch = {row['starting_bank']: row for row in csvrows(A2 / 'batch-rates.csv')}
    images = {}
    source_hashes = {}

    def embed(relative_path, expected_sha256=None, expected_size=None):
        if relative_path not in images:
            path = ROOT / relative_path
            content = path.read_bytes()
            if content[:8] != b'\x89PNG\r\n\x1a\n':
                raise ValueError(f'Expected PNG: {path}')
            dimensions = struct.unpack('>II', content[16:24])
            digest = hashlib.sha256(content).hexdigest()
            images[relative_path] = (dimensions, digest, base64.b64encode(content).decode('ascii'))
        dimensions, digest, _ = images[relative_path]
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(f'Image hash differs from measurement: {relative_path}')
        if expected_size and dimensions != expected_size:
            raise ValueError(f'Image dimensions differ from source: {relative_path}')
        return dimensions

    data = {'track': 'A', 'operating_points': OPERATING_POINTS, 'styles': STYLES,
            'codecs': CODECS, 'sources': {}}
    for source in SOURCES:
        source_path = f'experiments/kodak_style_routes/full24/input/sources/{source}.png'
        width, height = embed(source_path)
        source_data = {'source_path': source_path, 'width': width, 'height': height, 'a2': {}, 'codecs': {}}
        data['sources'][source] = source_data
        for style in STYLES:
            row = a2[source, style]
            decoded_path = f'results/A2/outputs/{source}/{style}.png'
            embed(decoded_path, row['output_sha256'], (width, height))
            source_data['a2'][style] = {
                'decoded_path': decoded_path, 'sha256': row['output_sha256'],
                'source_path': source_path, 'target_rank': int(row['target_rank']), 'csd': float(row['csd']),
                'operating_points': a2_points(row, sessions[source], batch['installed'], batch['first-use']),
                **metric_values(row),
            }
        for codec in CODECS:
            points = []
            for row in measurements:
                if (row['track'], row['codec'], row['rel_id']) != ('A', codec, source):
                    continue
                byte_count, bpp = int(row['bitstream_bytes']), float(row['bpp'])
                measured_source = row['source_path']
                if measured_source not in source_hashes:
                    source_hashes[measured_source] = hashlib.sha256((ROOT / measured_source).read_bytes()).hexdigest()
                if source_hashes[measured_source] != images[source_path][1]:
                    raise ValueError(f'Different input for {codec} {source}: {row["source_path"]}')
                if byte_count <= 0 or not math.isclose(bpp, byte_count * 8 / (width * height), rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f'Invalid bitstream rate for {codec} {source} {row["setting"]}')
                point = {key: value for key, value in row.items() if key not in METRICS}
                point.update(bitstream_bytes=byte_count, bpp=bpp, width=width, height=height, **metric_values(row))
                points.append(point)
            points.sort(key=lambda row: (row['bpp'], row['setting']))
            matches = point_matches(points)
            for match in matches.values():
                if match:
                    point = match['point']
                    embed(point['decoded_path'], point['sha256'], (width, height))
            source_data['codecs'][codec] = {'all_points': points, 'matches': matches}

    def json_dump(payload, **kwargs):
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, **kwargs).replace('<', '\\u003c')

    template = TEMPLATE.read_text(encoding='utf-8')
    html = template.replace('__DEMO_DATA__', json_dump(data, separators=(',', ':')))
    html = html.replace('__DEMO_IMAGES__', json_dump({path: b64 for path, (_, _, b64) in images.items()},
                                                       separators=(',', ':')))
    for name, content in [('demo_data.json', json_dump(data, indent=2) + '\n'), ('index.html', html)]:
        final = OUT / name
        temporary = final.with_suffix(final.suffix + '.tmp')
        temporary.write_text(content, encoding='utf-8')
        temporary.replace(final)
    print(f'Published {len(SOURCES)} sources, {len(images)} embedded PNGs, {len(measurements)} measurement rows')


if __name__ == '__main__':
    publish()
