"""Write a compact paired comparison for all observed 22 x 3 x 3 main outputs."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from PIL import Image

HERE = Path(__file__).resolve().parent
REPORT = HERE / 'report'
ROUTES = ('route1', 'route3', 'route4')


def load_csv(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((HERE / 'input/manifest.json').read_bytes())
    metrics = load_csv(REPORT / 'metrics.csv')
    summary = load_csv(REPORT / 'summary.csv')
    cells = {(r['source'], r['style'], r['route']): r for r in metrics if r['route'] != 'input'}
    receiver = json.loads((HERE / 'out/route3/receiver.json').read_bytes())
    groups = {(r['route'],r['scope'],r['label']): r for r in summary}
    sizes = {r: [] for r in ROUTES}
    for source in manifest['sources']:
        for style in manifest['styles']:
            for route in ROUTES:
                key = (source['id'], style['id'], route)
                cell = cells[key]
                path = (REPORT / cell['image']).resolve()
                receipt = json.loads(path.with_suffix('.json').read_bytes())
                packet = path.with_suffix({'route1':'.vaw','route3':'.vup','route4':'.zip'}[route])
                if cell['status'] != 'observed' or sha(path) != cell['sha256']:
                    raise ValueError(key)
                if route in ('route1','route3') and sha(packet) != receipt['packet_sha256']:
                    raise ValueError(packet)
                if route == 'route3':
                    check = receiver[f"{source['id']}/{style['id']}.vup"]
                    with Image.open(path) as image:
                        rgb = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
                    if not check['sender_rgb_match'] or check['rgb_sha256'] != rgb:
                        raise ValueError(key)
                sizes[route].append(packet.stat().st_size)
    text = ['# 三张 Kodak 图的 22 类风格拟合', '',
            '[图片对照](index.html) · [精选三例](contact-sheets/featured.jpg) · [逐图数据](metrics.csv)', '',
            '下表每个风格包含相同的三张源图。每格依次给出目标 CSD 余弦与源图 SSIM。粗体标出该风格三条路线中平均目标余弦最高的一组。', '',
            '|目标风格|路线 1|路线 3|路线 4|','|---|---:|---:|---:|']
    for style in manifest['styles']:
        label = style['id']
        rows = [groups[r,'style',label] for r in ROUTES]
        best = max(float(r['style_cosine']) for r in rows)
        formatted = []
        for row in rows:
            c, s = float(row['style_cosine']), float(row['source_ssim'])
            val = f'{c:.3f} / {s:.3f}'
            formatted.append(f'**{val}**' if c == best else val)
        text.append('|' + '|'.join([label, *formatted]) + '|')
    text += ['', '## 接收输入与复放', '',
             '|路线|图片数|每张完整文件平均字节|文件内容|','|---|---:|---:|---|']
    for route, description in zip(ROUTES, ('VAW2，含小尺寸 WebP 与共享风格向量','VUP，含独立场景风格向量',
                                            'ZIP，含两份向量、配置，以及启用锚定时所需的原图')):
        text.append(f'|{route}|{len(sizes[route])}|{mean(sizes[route]):,.0f}|{description}|')
    text += ['', '三个字节数按实际落盘文件计算。路线 4 的重放 ZIP 连同原图和收据封装，格式与用途均会影响大小。', '',
             'CSD 使用项目冻结编码器与训练集风格中心。训练参考本身仅有 20/66 被识别为目标风格，详见[参考图校准](reference_calibration_by_style.csv)。风格排名按这三张图作描述性比较。分辨率、提示词与接收端可用的原图信息见[实验方法](../README.md)。']
    (REPORT / '风格逐项对照.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('Verified', len(cells), 'images and',len(receiver),'receiver matches')


if __name__ == '__main__':
    main()
