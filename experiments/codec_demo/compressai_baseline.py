"""Encode and independently decode CompressAI MSE bitstreams for the A2 study."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import struct
import tempfile
import urllib.request

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'results/A2-codec-demo/baselines'
KODAK = ROOT / 'experiments/kodak_style_routes/full24/input/sources'
STYLED = ROOT / 'results/A2/outputs'
COVERAGE = {'mbt2018': 8, 'cheng2020-anchor': 6}
MODEL_IDS = {'mbt2018': 1, 'cheng2020-anchor': 2}
PHASE_ONE = ('kodim03', 'kodim13', 'kodim23')
# Magic, model ID, quality, width, height, latent height, latent width, Y bytes, Z bytes.
HEADER = struct.Struct('>4sBBIIIIII')
MAGIC = b'CA2M'
FIELDS = ('track', 'codec', 'rel_id', 'setting', 'bitstream_bytes', 'bpp', 'psnr',
          'ssim', 'source_path', 'decoded_path', 'bitstream_path', 'sha256', 'width',
          'height', 'source_sha256', 'bitstream_sha256', 'checkpoint_sha256')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def write_packet(path, codec, quality, width, height, packet):
    (y,), (z,) = packet['strings']
    path.write_bytes(HEADER.pack(MAGIC, MODEL_IDS[codec], quality, width, height,
                                 *packet['shape'], len(y), len(z)) + y + z)


def read_packet(path, codec, quality, width, height):
    data = path.read_bytes()
    magic, model_id, q, w, h, sy, sx, y_size, z_size = HEADER.unpack_from(data)
    if (magic, model_id, q, w, h) != (MAGIC, MODEL_IDS[codec], quality, width, height):
        raise ValueError(f'Invalid CompressAI header for {path}')
    if min(sy, sx, y_size, z_size) <= 0 or HEADER.size + y_size + z_size != len(data):
        raise ValueError(f'Invalid CompressAI stream lengths for {path}')
    y_end = HEADER.size + y_size
    return [[data[HEADER.size:y_end]], [data[y_end:]]], (sy, sx)


def metrics(source, decoded):
    mse = np.mean((source.astype(np.float64) - decoded) ** 2)
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    ssim = structural_similarity(source, decoded, data_range=255, channel_axis=-1,
                                 gaussian_weights=True, use_sample_covariance=False)
    return psnr, ssim


def cases(track, selected, styles):
    directory = KODAK if track == 'A' else STYLED
    if not selected:
        if track == 'A':
            selected = PHASE_ONE
        else:
            selected = [path.name for path in sorted(directory.glob('kodim*')) if path.is_dir()]
    for source in sorted(set(selected)):
        if not (source.startswith('kodim') and source[5:].isdigit()):
            raise ValueError(f'Invalid Kodak source ID {source!r}')
        if track == 'A':
            path = directory / f'{source}.png'
            if not path.is_file():
                raise FileNotFoundError(path)
            yield source, path
            continue
        source_directory = directory / source
        targets = sorted(source_directory.glob('*.png'))
        if styles:
            if any(Path(style).name != style or '/' in style or '\\' in style for style in styles):
                raise ValueError('Styles must be PNG stems.')
            targets = [source_directory / f'{style}.png' for style in sorted(set(styles))]
        if not targets:
            raise FileNotFoundError(source_directory)
        for path in targets:
            if not path.is_file():
                raise FileNotFoundError(path)
            yield f'{source}/{path.stem}', path


def save_rows(path, rows):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent,
                                     suffix='.tmp', delete=False) as stream:
        pending = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def row_matches(row, source_hash, checkpoint_hash, bitstream, decoded):
    return (row and row['source_sha256'] == source_hash
            and row['checkpoint_sha256'] == checkpoint_hash
            and decoded.is_file() and row['sha256'] == digest(decoded)
            and bitstream.is_file() and row['bitstream_sha256'] == digest(bitstream))


def cached_checkpoint(codec, quality, download):
    from compressai.zoo.image import model_urls
    import torch

    url = model_urls[codec]['mse'][quality]
    checkpoint = Path(torch.hub.get_dir()) / 'checkpoints' / Path(url).name
    expected_hash = checkpoint.name.split('-')[-1].split('.')[0]
    if download and not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {checkpoint.name} from {url}', flush=True)
        partial = checkpoint.with_suffix('.download')
        urllib.request.urlretrieve(url, partial)
        if not digest(partial).startswith(expected_hash):
            raise ValueError(f'Official checkpoint hash mismatch at {partial}')
        partial.replace(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Official MSE checkpoint must be cached at {checkpoint}')
    checkpoint_hash = digest(checkpoint)
    if not checkpoint_hash.startswith(expected_hash):
        raise ValueError(f'Official checkpoint hash mismatch at {checkpoint}')
    return checkpoint_hash


def run(args):
    import compressai
    from compressai.zoo import image_models
    import torch
    from torch.nn.functional import pad

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    compressai.set_entropy_coder('ans')
    print(f'CompressAI {compressai.__version__}; torch {torch.__version__}; CPU; '
          f'{args.threads} threads; ANS; deterministic algorithms', flush=True)

    if args.prefetch:
        for codec in args.models:
            for quality in args.qualities or range(1, COVERAGE[codec] + 1):
                print(codec, quality, cached_checkpoint(codec, quality, download=True), flush=True)
        return

    targets = [(rel_id, path, digest(path)) for rel_id, path in
               cases(args.track, args.sources, args.styles)]
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.manifest or (args.output / f'compressai_{args.track}_mse.csv')
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    if csv_path.exists():
        with csv_path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                rows[(row['codec'], int(row['setting'][1:]), row['rel_id'])] = row

    with torch.inference_mode():
        for codec in args.models:
            for quality in args.qualities or range(1, COVERAGE[codec] + 1):
                checkpoint_hash = cached_checkpoint(codec, quality, download=False)
                model = None
                for rel_id, source, source_hash in targets:
                    key = (codec, quality, rel_id)
                    setting = f'q{quality}'
                    stem = args.output / f'{codec}_mse' / setting / rel_id
                    bitstream, decoded = stem.with_suffix('.bin'), stem.with_suffix('.png')
                    if row_matches(rows.get(key), source_hash, checkpoint_hash, bitstream, decoded):
                        continue
                    if model is None:
                        model = image_models[codec](quality=quality, metric='mse', pretrained=True).cpu().eval()
                        model.update(force=True)
                    with Image.open(source) as image:
                        rgb = np.array(image.convert('RGB'))
                    height, width = rgb.shape[:2]
                    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
                    padded = pad(x, (0, (-width) % 64, 0, (-height) % 64), mode='reflect')
                    stem.parent.mkdir(parents=True, exist_ok=True)
                    write_packet(bitstream, codec, quality, width, height, model.compress(padded))
                    streams, shape = read_packet(bitstream, codec, quality, width, height)
                    reconstruction = model.decompress(streams, shape)['x_hat'][0, :, :height, :width]
                    if reconstruction.shape != x.shape[1:] or not torch.isfinite(reconstruction).all().item():
                        raise ValueError(f'Invalid decoded tensor for {bitstream}')
                    pixels = reconstruction.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
                    Image.fromarray(pixels).save(decoded)
                    psnr, ssim = metrics(rgb, pixels)
                    size = bitstream.stat().st_size
                    bpp = size * 8 / (width * height)
                    rows[key] = dict(track=args.track, codec=codec, rel_id=rel_id, setting=setting,
                                     bitstream_bytes=size, bpp=bpp, psnr=psnr, ssim=ssim,
                                     source_path=relative(source), decoded_path=relative(decoded),
                                     bitstream_path=relative(bitstream), sha256=digest(decoded), width=width,
                                     height=height, source_sha256=source_hash,
                                     bitstream_sha256=digest(bitstream), checkpoint_sha256=checkpoint_hash)
                    save_rows(csv_path, rows)
                    print(f'{codec} {setting} {rel_id} {bpp:.6f} bpp {psnr:.3f} dB', flush=True)
    print(f'{len(rows)} rows in {csv_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track', choices=('A', 'B'), default='A')
    parser.add_argument('--sources', nargs='+', help='Kodak IDs. Track A defaults to the Phase 1 subset.')
    parser.add_argument('--styles', nargs='+', help='Exact A2 PNG stems for Track B. Defaults to all.')
    parser.add_argument('--models', nargs='+', choices=COVERAGE, default=list(COVERAGE))
    parser.add_argument('--qualities', nargs='+', type=int, help='Quality subset for the selected model.')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output', type=Path, default=OUTPUT, help='Baseline output directory.')
    parser.add_argument('--manifest', type=Path, help='Dedicated CSV for an independent worker.')
    parser.add_argument('--prefetch', action='store_true', help='Only download and verify official checkpoints.')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.is_relative_to(ROOT / 'results/A2') or (
            args.manifest and args.manifest.resolve().is_relative_to(ROOT / 'results/A2')):
        parser.error('Outputs must be written outside results/A2.')
    if args.track == 'A' and args.styles:
        parser.error('Style selection is available for Track B.')
    if args.qualities and (len(args.models) != 1 or
                           any(q not in range(1, COVERAGE[args.models[0]] + 1) for q in args.qualities)):
        parser.error('Select one model and a valid quality subset for that model.')
    if args.threads < 1:
        parser.error('Use a positive thread count.')
    run(args)


if __name__ == '__main__':
    main()
