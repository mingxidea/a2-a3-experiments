"""Score Track A decoded PNGs against their sources using LPIPS v0.1 (AlexNet) and DISTS."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / 'results/A2-codec-demo/baselines'
FIELDS = ('track', 'codec', 'rel_id', 'setting', 'source_path', 'decoded_path',
          'source_sha256', 'sha256', 'lpips', 'dists')


def checked_digest(path, expected):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    full = hasher.hexdigest()
    if not full.startswith(expected):
        raise ValueError(f'SHA-256 mismatch at {path}')
    return full


def model_weights():
    checkpoint_dir = Path(torch.hub.get_dir()) / 'checkpoints'
    hashes = {}
    for name in ('alexnet-owt-7be5be79.pth', 'vgg16-397923af.pth', 'DISTS_weights-f5e65c96.pth'):
        path = checkpoint_dir / name
        hashes[name] = checked_digest(path, name.rsplit('-', 1)[1].split('.')[0])
    return checkpoint_dir, hashes


def inputs(paths):
    unique = set()
    for path in paths:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[k] for k in ('track', 'codec', 'rel_id', 'setting'))
                if key in unique:
                    raise ValueError(f'Duplicate FR input {key}')
                unique.add(key)
                yield row


def tensor(path, device):
    with Image.open(path) as image:
        rgb = np.array(image.convert('RGB'))
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255


def run(args):
    rows = list(inputs(args.inputs))
    if len(rows) != args.expected_rows:
        raise ValueError(f'Expected {args.expected_rows} FR pairs, got {len(rows)}')
    checkpoint_dir, weights = model_weights()
    import lpips
    import torchvision

    vendor = ROOT / 'work/kodak-nr/liqe/vendor'
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    import pyiqa

    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    lpips_metric = lpips.LPIPS(net='alex', version='0.1').eval().to(device)
    weights['lpips_v0.1_alex.pth'] = checked_digest(
        Path(lpips.__file__).parent / 'weights/v0.1/alex.pth', '')
    dists_metric = pyiqa.create_metric('dists', device=device,
                                     pretrained_model_path=str(checkpoint_dir / 'DISTS_weights-f5e65c96.pth'))
    print(f'PyTorch {torch.__version__}; torchvision {torchvision.__version__}; '
          f'pyiqa {pyiqa.__version__}; {device}; full-size RGB, float32', flush=True)
    for name, sha in weights.items():
        print(f'{name} {sha}', flush=True)

    scores = []
    with torch.inference_mode():
        for row in rows:
            source = ROOT / row['source_path']
            decoded = ROOT / row['decoded_path']
            checked_digest(source, row['source_sha256'])
            checked_digest(decoded, row['sha256'])
            ref, img = tensor(source, device), tensor(decoded, device)
            if ref.shape != img.shape:
                raise ValueError(f'FR sizes differ for {source} and {decoded}')
            lpips_score = lpips_metric(img, ref, normalize=True).item()
            dists_score = dists_metric(img, ref).item()
            if not math.isfinite(lpips_score) or not math.isfinite(dists_score):
                raise ValueError(f'Invalid FR score for {decoded}')
            result = {field: row[field] for field in FIELDS if field not in ('lpips', 'dists')}
            scores.append(dict(result, lpips=lpips_score, dists=dists_score))
            if len(scores) % 10 == 0:
                print(f'{len(scores)}/{len(rows)} FR scores verified', flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(scores)
    temporary.replace(args.output)
    print(f'{len(scores)} FR scores in {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, nargs='+', default=[
        BASELINES / 'compressai_A_mse.csv', BASELINES / 'vvc_vtm_a_yuv444.csv'])
    parser.add_argument('--output', type=Path, default=BASELINES / 'fr_supplement_A.csv')
    parser.add_argument('--expected-rows', type=int, default=63)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(ROOT / 'results/A2'):
        parser.error('Outputs must be written outside results/A2.')
    run(args)


if __name__ == '__main__':
    main()
