"""Prepare group-safe preference data and fine-tune the existing PyIQA TOPIQ-NR."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from preference_model.data import digest, write_json
from .files import ROOT, OUTPUT, WORK, read_csv, read_dataset, rating_matrix, write_csv

DEST = OUTPUT / 'topiq-v1'
DATA = DEST / 'data'
LOCK = OUTPUT / 'phase3/cloud-selection/selection-lock.json'
SEED = 20261120
FIELDS = ['id', 'path', 'group', 'author_style', 'split', 'score', 'png_sha256']


def prepare():
    rows, _ = read_dataset(WORK / 'phase2-v2')
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    styles = lock['selected_in_order']
    if len(set(styles)) != 10:
        raise ValueError('Expected ten unique frozen styles')
    groups = sorted({r['group'] for r in rows if r['split'] == 'train'})
    random.Random(SEED).shuffle(groups)
    dev_groups = set(groups[:max(1, len(groups) // 5)])
    # Read labels only for historical train/selection images. The final test stays sealed.
    positions = [i for i, r in enumerate(rows) if r['split'] != 'test']
    labels = rating_matrix(OUTPUT, styles, positions)
    sources = [{'path': str(p.relative_to(ROOT)).replace('\\', '/'), 'sha256': digest(p)}
               for p in [WORK/'phase2-v2/manifest.csv', WORK/'phase2-v2/order.csv', LOCK]
               + [OUTPUT/'ratings'/f'{s}.txt' for s in styles]]
    hashes, splits = {}, {}
    for pos in positions:
        row = rows[pos]
        path = ROOT / row['path']
        hashes[row['id']] = digest(path)
        split = 'selection' if row['split'] == 'val' else ('dev' if row['group'] in dev_groups else 'train')
        old_split = splits.setdefault(hashes[row['id']], split)
        if old_split != split:
            raise ValueError(f'Identical image crosses splits: {row["id"]}')
    counts = Counter()
    for j, style in enumerate(styles):
        records = []
        for i, pos in enumerate(positions):
            row = rows[pos]
            split = 'selection' if row['split'] == 'val' else ('dev' if row['group'] in dev_groups else 'train')
            records.append([row['id'], row['path'], row['group'], row['style'], split,
                            int(labels[i, j]), hashes[row['id']]])
        write_csv(DATA/f'{style}.csv', FIELDS, records)
        counts = Counter(r[4] for r in records)
    manifests = {s: digest(DATA/f'{s}.csv') for s in styles}
    write_json(DATA/'protocol.json', {
        'schema': 1, 'seed': SEED, 'styles': styles, 'counts_per_style': dict(counts),
        'label_source': 'original 1-10 visual ratings from simulated preference raters',
        'split_policy': '20% of historical training groups become internal dev; historical selection is separately marked',
        'test_images_sealed': sum(r['split'] == 'test' for r in rows),
        'inputs': sources, 'manifests_sha256': manifests,
        'preprocessing': 'EXIF transpose, RGB, resize 256x256; no flip augmentation',
        'objective': 'MSE on (score-1)/9; train TOPIQ attention and regression layers, freeze ResNet50',
        'selection_used_in_cloud_shortlist': True,
        'final_test_use': 'requires a separately authorized frozen final evaluation',
    })
    print(json.dumps({'styles': styles, 'counts_per_style': dict(counts), 'sealed_test': 333}))


def checked_rows(style):
    protocol = json.loads((DATA/'protocol.json').read_text(encoding='utf-8'))
    if style not in protocol['styles']:
        raise ValueError('Style must belong to the frozen ten')
    if digest(DATA/f'{style}.csv') != protocol['manifests_sha256'][style]:
        raise ValueError('Training manifest changed; prepare a new version')
    rows = read_csv(DATA/f'{style}.csv')
    groups = {}
    for r in rows:
        if groups.setdefault(r['group'], r['split']) != r['split']:
            raise ValueError('Source group crosses training splits')
        if not 1 <= float(r['score']) <= 10 or digest(ROOT/r['path']) != r['png_sha256']:
            raise ValueError(f'Invalid label or image hash: {r["id"]}')
    return rows


def load_network(weights=None, checkpoint=None):
    import torch
    # Isolate additions to the project; keep the original Python environment intact.
    for vendor in [ROOT/'work/kodak-nr/liqe/vendor', ROOT/'work/topiq/vendor']:
        sys.path.insert(0, str(vendor))
    from pyiqa.archs.topiq_arch import CFANet
    net = CFANet(use_ref=False, backbone_pretrain=False, pretrained=False)
    if weights:
        state = torch.load(weights, map_location='cpu', weights_only=True)
        net.load_state_dict(state.get('params', state), strict=True)
    if checkpoint:
        net.load_state_dict(checkpoint['network'], strict=True)
    for p in net.semantic_model.parameters():
        p.requires_grad = False
    return net


def image_tensor(path, size):
    import torch
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB').resize((size, size), Image.Resampling.BICUBIC)
        array = np.asarray(im, dtype=np.float32).copy() / 255.
    return torch.from_numpy(array).permute(2, 0, 1)


def atomic_checkpoint(path, value):
    import torch
    staged = path.with_suffix('.partial')
    torch.save(value, staged)
    staged.replace(path)


def infer(net, rows, device, size):
    import torch
    net.eval()
    predictions = []
    with torch.no_grad():
        for r in rows:
            x = image_tensor(ROOT/r['path'], size).unsqueeze(0).to(device)
            predictions.append(float((1 + 9 * net(x).flatten()[0]).clamp(1, 10)))
    return np.asarray(predictions)


def train(args):
    import torch
    from scipy.stats import spearmanr
    rows = checked_rows(args.style)
    train_rows = [r for r in rows if r['split'] == 'train']
    dev_rows = [r for r in rows if r['split'] == 'dev']
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.smoke:
        train_rows, dev_rows = train_rows[:4], dev_rows[:4]
    elif not args.weights:
        raise ValueError('Formal fine-tuning requires official pretrained --weights')
    out = args.out or DEST/('smoke' if args.smoke else 'frozen-runs')/args.style
    if (out/'last.pt').exists() and not args.resume:
        raise ValueError('Existing run: use --resume or a new --out directory')
    if args.resume and not (out/'last.pt').exists():
        raise ValueError('Resume checkpoint is missing')
    out.mkdir(parents=True, exist_ok=True)
    signature = {
        'style': args.style, 'manifest': digest(DATA/f'{args.style}.csv'),
        'pretrained': digest(args.weights) if args.weights else None,
        'smoke': args.smoke, 'size': args.size, 'lr': args.lr,
        'backbone_policy': 'frozen_parameters_and_batchnorm_buffers',
        'train_ids_sha256': hashlib.sha256(json.dumps([r['id'] for r in train_rows]).encode()).hexdigest(),
        'torch': str(torch.__version__), 'seed': SEED,
    }
    checkpoint = torch.load(out/'last.pt', map_location='cpu', weights_only=True) if args.resume else None
    if checkpoint and checkpoint['signature'] != signature:
        raise ValueError('Resume configuration or inputs differ')
    device = torch.device(args.device)
    net = load_network(args.weights, checkpoint).to(device)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr)
    start, best = 0, float('inf')
    if checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        start, best = checkpoint['epoch'], checkpoint['best_mae']
        torch.set_rng_state(checkpoint['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(checkpoint['rng_cuda'])
        if args.epochs <= start:
            raise ValueError('Resume must request a total epoch count greater than completed epochs')
    initial = {name: p.detach().clone() for name, p in net.score_linear.named_parameters()}
    initial_buffers = {name: b.detach().clone() for name,b in net.semantic_model.named_buffers()}
    history = list(checkpoint['history']) if checkpoint else []
    before = infer(net, dev_rows, device, args.size)
    median = float(np.median([float(r['score']) for r in train_rows]))
    target = np.array([float(r['score']) for r in dev_rows])
    started = time.monotonic()
    for epoch in range(start, args.epochs):
        net.train()
        net.semantic_model.eval()
        order = list(range(len(train_rows)))
        random.Random(SEED + epoch).shuffle(order)
        losses = []
        for i in order:
            r = train_rows[i]
            x = image_tensor(ROOT/r['path'], args.size).unsqueeze(0).to(device)
            y = torch.tensor([(float(r['score'])-1)/9], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = net(x).flatten()
            loss = torch.nn.functional.mse_loss(prediction, y)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
            if len(losses) % 128 == 0:
                print(json.dumps({'style': args.style, 'epoch': epoch+1,
                                  'trained': len(losses), 'total': len(order)}), flush=True)
        pred = infer(net, dev_rows, device, args.size)
        mae = float(np.abs(pred-target).mean())
        record = {'epoch': epoch+1, 'loss': float(np.mean(losses)), 'dev_mae': mae}
        history.append(record)
        state = {'network': net.state_dict(), 'optimizer': optimizer.state_dict(),
                 'signature': signature, 'epoch': epoch+1, 'best_mae': min(best, mae),
                 'history': history, 'rng_cpu': torch.get_rng_state(),
                 'rng_cuda': torch.cuda.get_rng_state() if device.type == 'cuda' else None}
        if mae < best:
            atomic_checkpoint(out/'best.pt', {**{k: state[k] for k in ['network','signature','epoch']},
                                             'dev_predictions': pred.tolist()})
            best = mae
        atomic_checkpoint(out/'last.pt', state)
        write_json(out/'history.json', history)
        print(json.dumps(record), flush=True)
    state = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    restored = load_network(checkpoint=state).to(device)
    pred = infer(restored, dev_rows, device, args.size)
    expected = np.asarray(state['dev_predictions']) if 'dev_predictions' in state else (
        infer(net, dev_rows, device, args.size) if state['epoch'] == args.epochs else None)
    reload_error = float(np.abs(pred-expected).max()) if expected is not None else None
    rho = float(spearmanr(pred, target).statistic) if len(set(pred)) > 1 and len(set(target)) > 1 else None
    pairs = [(i,j) for i in range(len(dev_rows)) for j in range(i)
             if dev_rows[i]['group'] != dev_rows[j]['group'] and abs(target[i]-target[j]) >= 2]
    random.Random(SEED).shuffle(pairs)
    pairs = pairs[:1000]
    pair_accuracy = float(np.mean([.5 if pred[i] == pred[j] else
                          float((pred[i]>pred[j]) == (target[i]>target[j])) for i,j in pairs])) if pairs else None
    report = {'signature': signature, 'train_images': len(train_rows), 'dev_images': len(dev_rows),
              'dev_groups': len({r['group'] for r in dev_rows}), 'initial_dev_mae': float(np.abs(before-target).mean()),
              'best_dev_mae': float(np.abs(pred-target).mean()), 'constant_baseline_mae': float(np.abs(median-target).mean()),
              'dev_spearman': rho, 'regression_weights_changed': any(not torch.equal(p, initial[n]) for n,p in net.score_linear.named_parameters()),
              'backbone_buffers_unchanged': all(torch.equal(b,initial_buffers[n]) for n,b in net.semantic_model.named_buffers()),
              'clear_pair_accuracy': pair_accuracy, 'clear_pairs': len(pairs),
              'pair_rule': 'different source groups; absolute label difference >= 2; seed-fixed sample of at most 1000; predicted tie counts as 0.5',
              'reload_max_abs_error': reload_error, 'seconds': time.monotonic()-started,
              'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
              'peak_gpu_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
              'best_sha256': digest(out/'best.pt'), 'final_test_evaluated': False}
    write_csv(out/'dev-predictions.csv', ['id','group','score','prediction'],
              ([r['id'],r['group'],r['score'],float(p)] for r,p in zip(dev_rows,pred)))
    write_json(out/'verification.json', report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    predict = sub.add_parser('predict')
    predict.add_argument('--checkpoint', type=Path, required=True)
    predict.add_argument('--image', type=Path, nargs='+', required=True)
    predict.add_argument('--out', type=Path, required=True)
    predict.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    run = sub.add_parser('train')
    run.add_argument('--style', required=True)
    run.add_argument('--weights', type=Path)
    run.add_argument('--out', type=Path)
    run.add_argument('--resume', action='store_true')
    run.add_argument('--smoke', action='store_true')
    run.add_argument('--epochs', type=int, default=1)
    run.add_argument('--size', type=int, default=256)
    run.add_argument('--lr', type=float, default=1e-4)
    run.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'predict':
        import torch
        torch.set_num_threads(2)
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        signature = state['signature']
        net = load_network(checkpoint=state).to(args.device)
        rows = [{'path': str(p.resolve(strict=True))} for p in args.image]
        predictions = infer(net, rows, args.device, signature['size'])
        write_csv(args.out, ['image','png_sha256','style','prediction','label_source','smoke_checkpoint'],
                  ([r['path'],digest(r['path']),signature['style'],float(value),
                    'synthetic_surrogate_prediction',signature['smoke']] for r,value in zip(rows,predictions)))
        print(f'Scored {len(rows)} images with {signature["style"]}')
    else:
        if args.epochs < 1 or args.size < 128 or args.lr <= 0:
            parser.error('epochs >= 1, size >= 128 and lr > 0 are required')
        train(args)


if __name__ == '__main__':
    main()
