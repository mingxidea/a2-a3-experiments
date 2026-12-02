"""Train ten independent preference regressors on frozen TOPIQ-FR pair features."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from preference_model.data import digest, write_json
from .files import OUTPUT, ROOT, WORK, atomic_savez, rating_matrix, read_csv, read_dataset, write_csv
from .topiq import SEED, atomic_checkpoint, image_tensor


OUT = OUTPUT / 'new-ten-20261121' / 'fr'
CACHE = WORK / 'new-ten-20261121' / 'fr'
ROSTER = OUTPUT / 'spatial-sender/content-guard/实用十类及独立成绩.csv'
MODEL = 'cfanet_fr_kadid_res50'
OFFICIAL_SHA256 = '2c4cc61d1377b16d3ae85e19b7c0bb46ab70f285aada61a42692ef7908765c5e'
OFFICIAL_URL = ('https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/'
                '1f172bb5a161c2d44b32785b6de9e58499c21876/'
                'cfanet_fr_kadid_res50-2c4cc61d.pth')
FIELDS = ['index', 'id', 'author_style', 'group', 'split', 'target', 'reference',
          'target_sha256', 'reference_sha256']


def load_pairs():
    frozen = WORK / 'phase2-v2'
    pairs_file = WORK / 'source_pairs.csv'
    rows, styles_available = read_dataset(frozen)
    styles = [r['style'] for r in sorted(read_csv(ROSTER), key=lambda row: int(row['position']))]
    if len(set(styles)) != 10 or len(styles) != 10 or not set(styles) <= set(styles_available):
        raise ValueError('Expected ten distinct styles from the latest frozen roster')
    official_pairs = read_csv(pairs_file)
    pairs = {r['id']: r for r in official_pairs}
    if len(pairs) != len(official_pairs) or set(pairs) != {r['id'] for r in rows}:
        raise ValueError('Source pairs must match the frozen image IDs exactly')
    official_hashes = json.loads((frozen / 'official-sha256.json').read_text(encoding='utf-8'))
    groups = sorted({r['group'] for r in rows if r['split'] == 'train'})
    random.Random(SEED).shuffle(groups)
    dev_groups = set(groups[:len(groups) // 5])
    positions, records = [], []
    seen_hashes = {}
    split_counts = Counter()
    for pos, row in enumerate(rows):
        pair = pairs[row['id']]
        source_id = row['id'].replace('/tar/', '/src/')
        if pair['src_id'] != source_id:
            raise ValueError(f'Unexpected source pairing for {row["id"]}')
        target_hash, ref_hash = pair['target_sha256'], pair['source_sha256']
        if official_hashes[row['id']] != target_hash or official_hashes[source_id] != ref_hash:
            raise ValueError(f'Official pair digest differs for {row["id"]}')
        split = row['split']
        if split == 'train' and row['group'] in dev_groups:
            split = 'dev'
        for fingerprint in (target_hash, ref_hash):
            if seen_hashes.setdefault(fingerprint, split) != split:
                raise ValueError(f'Identical image bytes cross splits for {row["id"]}')
        split_counts[split] += 1
        if split in {'train', 'dev'}:
            reference = (WORK / 'sources' / source_id).relative_to(ROOT).as_posix()
            records.append(dict(zip(FIELDS, (row['index'], row['id'], row['style'], row['group'],
                                            split, row['path'], reference, target_hash, ref_hash))))
            positions.append(pos)
    if split_counts != Counter(train=1529, dev=429, val=314, test=333):
        raise ValueError(f'Unexpected counts in the frozen manifest: {split_counts}')
    labels = rating_matrix(OUTPUT, styles, positions)
    tracked = [frozen / 'manifest.csv', frozen / 'order.csv', frozen / 'official-sha256.json',
               pairs_file, ROSTER, *(OUTPUT / 'ratings' / f'{s}.txt' for s in styles)]
    protocol = {
        'styles': styles, 'split_seed': SEED, 'frozen_split_counts': dict(split_counts),
        'train_and_dev_groups': {split: len({r['group'] for r in records if r['split'] == split})
                                 for split in ('train', 'dev')},
        'train_author_style_counts': dict(Counter(r['author_style'] for r in records if r['split'] == 'train')),
        'label_source': 'existing 1–10 simulated preferences, one original score column per target style',
        'pair_policy': 'OmniConsistency official target and corresponding unstyled source reference',
        'test_used': 0, 'historical_selection_used': 0,
        'input_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in tracked},
    }
    return records, labels, protocol


def network():
    for vendor in [ROOT/'work/kodak-nr/liqe/vendor', ROOT/'work/topiq/vendor']:
        sys.path.insert(0, str(vendor))
    from pyiqa.archs.topiq_arch import CFANet

    return CFANet(model_name=MODEL, use_ref=True, backbone_pretrain=False, pretrained=False)


def bootstrap(weights, init_mode):
    import torch

    torch.manual_seed(SEED)
    net = network()
    weight_hash = digest(weights)
    state = torch.load(weights, map_location='cpu', weights_only=True)
    state = state.get('params', state)
    if init_mode == 'official-fr':
        if weight_hash != OFFICIAL_SHA256:
            raise ValueError('Checkpoint SHA-256 differs from the official KADID checkpoint')
        net.load_state_dict(state, strict=True)
        description = 'official TOPIQ-FR KADID checkpoint; strict state-dict load'
    else:
        frozen = net.state_dict()
        for name, value in state.items():
            if name.startswith(('weight_pool.', 'dim_reduce.')) or name not in frozen:
                continue
            if value.shape != frozen[name].shape:
                raise ValueError(f'Unexpected transfer shape for {name}')
            frozen[name] = value
        for level in range(len(net.dim_reduce)):
            name = f'dim_reduce.{level}.0.weight'
            w = state[name]
            frozen[name] = torch.cat((1.5 * w, .35 * w, .15 * w), dim=1)
            name = f'dim_reduce.{level}.0.bias'
            frozen[name] = state[name]
            for name in frozen:
                if name.startswith(f'weight_pool.{level}.'):
                    frozen[name].zero_()
        net.load_state_dict(frozen, strict=True)
        description = ('archived TOPIQ-NR KonIQ transfer into TOPIQ-FR: copied compatible tensors; '
                       'expanded target/reference/difference projections and initial constant 0.5 gates')
    return net, {'mode': init_mode, 'description': description, 'input_sha256': weight_hash,
                 'official_url': OFFICIAL_URL, 'official_sha256': OFFICIAL_SHA256,
                 'input_filename': weights.name}


def checked_image(row, role, size):
    path = ROOT / row[role]
    if digest(path) != row[f'{role}_sha256']:
        raise ValueError(f'Unexpected {role} image contents for {row["id"]}')
    return image_tensor(path, size)


def extract(args):
    import torch

    started = time.monotonic()
    rows, labels, protocol = load_pairs()
    net, initialization = bootstrap(args.weights, args.initialization)
    protocol |= {'initialization': initialization, 'input_size': args.size, 'torch': str(torch.__version__),
                 'extract_device': args.device, 'extract_batch_size': args.batch_size,
                 'feature': 'original TOPIQ-FR 256D features immediately before score_linear',
                 'preprocessing': 'EXIF transpose; RGB; square bicubic resize applied to both images',
                 'code_sha256': digest(Path(__file__))}
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / 'features.npz'
    partial = CACHE / 'features-incomplete.npz'
    meta = CACHE / 'extraction-protocol.json'
    if meta.exists() and json.loads(meta.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Existing extraction used different inputs or configuration')
    write_json(meta, protocol)
    if cache.exists() and (OUT / 'protocol.json').exists():
        print('Feature extraction already complete', flush=True)
        return
    features = []
    if partial.exists():
        with np.load(partial, allow_pickle=False) as previous:
            if previous['ids'].tolist() != [r['id'] for r in rows[:len(previous['ids'])]]:
                raise ValueError('Partial feature cache mismatches the pair manifest')
            features.append(previous['features'])
    offset = sum(len(f) for f in features)
    base = OUT / 'shared-feature-extractor.pt'
    if not base.exists():
        atomic_checkpoint(base, {'network': net.state_dict(), 'initialization': initialization,
                                 'input_size': args.size})
    net.requires_grad_(False).eval().to(device=args.device, memory_format=torch.channels_last)
    activations = []

    def capture(_module, inputs):
        activations.append(inputs[0])

    hook = net.score_linear.register_forward_pre_hook(capture)
    with torch.inference_mode():
        for begin in range(offset, len(rows), args.batch_size):
            batch = rows[begin:begin + args.batch_size]
            target, reference = [torch.stack([checked_image(r, role, args.size) for r in batch])
                                 .to(device=args.device, memory_format=torch.channels_last)
                                 for role in ('target', 'reference')]
            net(target, reference)
            if len(activations) != 1 or not torch.isfinite(activations[0]).all():
                raise ValueError('Expected one finite pre-regression TOPIQ-FR feature batch')
            features.append(activations.pop().cpu().numpy())
            end = begin + len(batch)
            if end // 128 > begin // 128:
                atomic_savez(partial, ids=np.asarray([r['id'] for r in rows[:end]]),
                             features=np.concatenate(features))
                print(json.dumps({'pairs': end, 'total': len(rows),
                                  'seconds': round(time.monotonic()-started, 1)}), flush=True)
    hook.remove()
    atomic_savez(cache, ids=np.asarray([r['id'] for r in rows]), features=np.concatenate(features),
                 labels=labels, base_sha256=digest(base))
    partial.unlink(missing_ok=True)
    write_csv(OUT / 'pair-manifest.csv', FIELDS + protocol['styles'],
              ([r[field] for field in FIELDS] + label.tolist() for r, label in zip(rows, labels)))
    write_json(OUT / 'protocol.json', protocol | {'feature_extraction_seconds': time.monotonic()-started,
                                                 'feature_cache_sha256': digest(cache),
                                                 'pair_manifest_sha256': digest(OUT / 'pair-manifest.csv'),
                                                 'shared_model_sha256': digest(base)})


def read_base():
    import torch

    base = OUT / 'shared-feature-extractor.pt'
    state = torch.load(base, map_location='cpu', weights_only=True)
    net = network()
    net.load_state_dict(state['network'], strict=True)
    net.requires_grad_(False).eval()
    return net, state['input_size'], digest(base)


def scaled(score):
    return (1 + 9 * score.flatten()).clamp(1, 10)


def metrics(pred, target):
    from scipy.stats import spearmanr

    rho = float(spearmanr(pred, target).statistic) if np.ptp(pred) and np.ptp(target) else None
    return {'mae': float(np.abs(pred-target).mean()), 'spearman': rho}


def fit(args):
    import torch

    started = time.monotonic()
    base, size, base_hash = read_base()
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    cache = CACHE / 'features.npz'
    manifest = OUT / 'pair-manifest.csv'
    if digest(cache) != protocol['feature_cache_sha256'] or digest(manifest) != protocol['pair_manifest_sha256']:
        raise ValueError('Frozen extracted features or pair manifest changed')
    rows = read_csv(manifest)
    styles = protocol['styles']
    with np.load(cache, allow_pickle=False) as data:
        if (data['ids'].tolist() != [r['id'] for r in rows] or str(data['base_sha256']) != base_hash
                or data['labels'].tolist() != [[int(r[s]) for s in styles] for r in rows]):
            raise ValueError('Cached I/O does not match the frozen feature extractor and labels')
        x, y = torch.from_numpy(data['features']), torch.from_numpy(data['labels']).float()
    train_mask = torch.tensor([r['split'] == 'train' for r in rows])
    dev_rows = [r for r in rows if r['split'] == 'dev']
    xt, xv = x[train_mask], x[~train_mask]
    pair = dev_rows[0]
    target = checked_image(pair, 'target', size).unsqueeze(0)
    reference = checked_image(pair, 'reference', size).unsqueeze(0)
    alternate_ref_row = next(r for r in dev_rows if r['group'] != pair['group'])
    other_reference = checked_image(alternate_ref_row, 'reference', size).unsqueeze(0)
    initial = copy.deepcopy(base.score_linear)
    report = []
    for column, style in enumerate(styles):
        style_started = time.monotonic()
        run = OUT / style
        run.mkdir(exist_ok=True)
        head = copy.deepcopy(initial).requires_grad_(True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
        train_y, dev_y = y[train_mask, column], y[~train_mask, column].numpy()
        generator = torch.Generator().manual_seed(SEED)
        losses, steps = [], 0
        for epoch in range(args.epochs):
            running_loss = 0.
            order = torch.randperm(len(xt), generator=generator)
            for idx in order.split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                prediction = head(xt[idx]).flatten()
                loss = torch.nn.functional.mse_loss(prediction, (train_y[idx]-1) / 9)
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite training loss for {style}')
                loss.backward()
                optimizer.step()
                running_loss += float(loss.detach()) * len(idx)
                steps += 1
            losses.append({'epoch': epoch + 1, 'train_mse': running_loss / len(xt)})
        model = run / 'head.pt'
        signature = {'style': style, 'base_sha256': base_hash, 'input_size': size, 'epochs': args.epochs,
                     'learning_rate': args.lr, 'batch_size': args.batch_size, 'seed': SEED,
                     'optimizer': 'AdamW', 'target': '(simulated_score-1)/9',
                     'pair_manifest_sha256': protocol['pair_manifest_sha256']}
        atomic_checkpoint(model, {'head': head.state_dict(), 'signature': signature})
        restored = load_head(base, model, base_hash)
        changes = {name: float((p.detach() - initial.state_dict()[name]).abs().max())
                   for name, p in restored.named_parameters()}
        with torch.inference_mode():
            pred = scaled(head(xv)).numpy()
            pred_reloaded = scaled(restored(xv)).numpy()
            start_pred = scaled(initial(xv)).numpy()
            base.score_linear = restored
            pair_output = base(target, reference)
            other_output = base(target, other_reference)
            raw_pair = scaled(pair_output).item()
            raw_other = scaled(other_output).item()
            expected_raw = scaled(restored(xv[:1])).item()
        reload_error = float(np.abs(pred - pred_reloaded).max())
        native_error = abs(raw_pair - expected_raw)
        if (reload_error or native_error > .02 or not all(v > 0 for v in changes.values())
                or pair_output.item() == other_output.item()):
            raise ValueError(f'Failed train/reload/native-pair verification for {style}')
        result = {'style': style, 'train_pairs': len(xt), 'dev_pairs': len(xv),
                  'dev': metrics(pred, dev_y), 'before_training_dev': metrics(start_pred, dev_y),
                  'median_baseline_dev_mae': float(np.abs(float(torch.quantile(train_y, .5))-dev_y).mean()),
                  'train_history': losses, 'optimizer_steps': steps, 'parameter_max_abs_deltas': changes,
                  'reload_max_abs_error': reload_error, 'native_vs_cached_score_abs_error': native_error,
                  'native_pair_check': {'target': pair['id'], 'reference': pair['reference'],
                                        'different_reference': alternate_ref_row['reference'],
                                        'prediction': raw_pair, 'different_reference_prediction': raw_other,
                                        'normalized_raw_prediction': pair_output.item(),
                                        'different_reference_normalized_raw_prediction': other_output.item()},
                  'head_sha256': digest(model), 'base_sha256': base_hash, 'final_test_used': 0,
                  'seconds': time.monotonic()-style_started}
        write_json(run / 'verification.json', result)
        write_csv(run / 'dev-predictions.csv', ['id', 'group', 'score', 'prediction'],
                  ([r['id'], r['group'], label, p] for r, label, p in zip(dev_rows, dev_y, pred)))
        report.append(result)
        print(json.dumps({'style': style, 'dev': result['dev'], 'optimizer_steps': steps,
                          'seconds': round(result['seconds'], 2)}), flush=True)
    write_csv(OUT / 'metrics.csv', ['style', 'train_pairs', 'dev_pairs', 'optimizer_steps', 'dev_mae',
                                    'dev_spearman', 'initial_dev_mae', 'median_baseline_dev_mae',
                                    'reload_max_abs_error', 'native_vs_cached_score_abs_error', 'head_sha256'],
              ([r['style'], r['train_pairs'], r['dev_pairs'], r['optimizer_steps'], r['dev']['mae'],
                r['dev']['spearman'], r['before_training_dev']['mae'], r['median_baseline_dev_mae'],
                r['reload_max_abs_error'], r['native_vs_cached_score_abs_error'], r['head_sha256']] for r in report))
    write_json(OUT / 'verification.json', {'models': report, 'final_test_used': 0,
                                          'elapsed_fit_seconds': time.monotonic()-started})


def load_head(base, path, base_sha):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['signature']['base_sha256'] != base_sha:
        raise ValueError('Head checkpoint requires a different TOPIQ-FR shared model')
    head = copy.deepcopy(base.score_linear)
    head.load_state_dict(state['head'], strict=True)
    return head.requires_grad_(False).eval()


def predict(args):
    import torch

    base, size, base_sha = read_base()
    if len(args.target) != len(args.reference):
        raise ValueError('Supply exactly one corresponding original image for each target image')
    if args.style not in json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))['styles']:
        raise ValueError('The requested style did not belong to the latest ten')
    base.score_linear = load_head(base, OUT / args.style / 'head.pt', base_sha)
    base.to(args.device)
    predictions = []
    with torch.inference_mode():
        for target, reference in zip(args.target, args.reference):
            x, y = [image_tensor(p, size).unsqueeze(0).to(args.device) for p in (target, reference)]
            predictions.append([str(target), str(reference), args.style, scaled(base(x, y)).item()])
    write_csv(args.out, ['target', 'reference', 'style', 'synthetic_preference_prediction'], predictions)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=6)
    sub = parser.add_subparsers(dest='command', required=True)
    ext = sub.add_parser('extract')
    ext.add_argument('--weights', type=Path, required=True)
    ext.add_argument('--initialization', choices=['official-fr', 'transfer-nr'], default='official-fr')
    ext.add_argument('--size', type=int, default=192)
    ext.add_argument('--batch-size', type=int, default=6)
    ext.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    train = sub.add_parser('fit')
    train.add_argument('--epochs', type=int, default=12)
    train.add_argument('--lr', type=float, default=.0002)
    train.add_argument('--batch-size', type=int, default=64)
    inference = sub.add_parser('predict')
    inference.add_argument('--target', type=Path, nargs='+', required=True)
    inference.add_argument('--reference', type=Path, nargs='+', required=True)
    inference.add_argument('--style', required=True)
    inference.add_argument('--out', type=Path, required=True)
    inference.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    if args.threads < 1 or getattr(args, 'batch_size', 1) < 1:
        parser.error('Threads and batch size must be positive')
    if args.command == 'extract' and args.size < 128:
        parser.error('Image size must be at least 128 pixels')
    if args.command == 'fit' and (args.epochs < 1 or args.lr <= 0):
        parser.error('Epochs and learning rate must be positive')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    {'extract': extract, 'fit': fit, 'predict': predict}[args.command](args)


if __name__ == '__main__':
    main()
