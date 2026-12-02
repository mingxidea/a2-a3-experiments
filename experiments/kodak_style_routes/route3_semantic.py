"""Optional sender-only frozen Qwen style-residual objective for native route 3."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import torch
import torch.nn.functional as F

import route3
from route3 import (CAPTION, STYLE_WEIGHT, VECTOR_SIZE, content_features, decoded_pixels,
                    pixel_losses, rgb_tensor, strict, style_signature, verified_image)


def get_sender_backend(native, captions):
    cloud = strict.CLOUD
    args = SimpleNamespace(
        model=Path(os.environ.get('STRICT_MODEL', cloud / 'vaa-r5/models/Qwen-Image')),
        upstream=Path(os.environ.get('STRICT_UPSTREAM', cloud / 'vaa-r5/src/upstream')),
        vaa=Path(os.environ.get('STRICT_VAA', cloud / 'omni22-cfg-trial-20261120/runtime')),
    )
    native.codec.load_upstream(args)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    backend, cache = native.load_backend(args, sorted(captions), profile=(8, VECTOR_SIZE, 0))
    native.codec.onevector.set_strength(backend.model, strict.GAIN)
    return backend, cache


def gpu_embedding(cache, caption):
    return [tensor.cuda() for tensor in cache[caption]]


def frozen_prediction(native, backend, noise, timestep, embedding):
    model = backend.model
    previous_training = model.training
    model.eval()
    native.codec.onevector.enable(model, False)
    try:
        with torch.no_grad():
            return backend.predict(noise, timestep, embedding)
    finally:
        native.codec.onevector.enable(model, True)
        model.train(previous_training)


def train(args):
    native, read, write = strict.get_modules()
    root = args.manifest.parent
    manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    sources = [row for row in manifest['sources'] if not args.sources or row['id'] in args.sources]
    styles = [row for row in manifest['styles'] if not args.styles or row['id'] in args.styles]
    if not sources or not styles:
        raise ValueError('No matching scenes or styles')
    settings = dict(bits=8, shared_model=strict.profile_id(native), rank=8,
                    seed=strict.SEED, projection_seed=0, denoise_steps=1, caption=CAPTION)
    prompts = json.loads(args.prompts.read_text(encoding='utf-8-sig'))
    neutral_prompts = {row['id']: row['caption'] for row in sources}
    styled_prompts = {(row['id'], style['id']): f"{row['caption']} {prompts[style['id']]}"
                      for row in sources for style in styles}
    backend, cache = get_sender_backend(native, {CAPTION, *neutral_prompts.values(), *styled_prompts.values()})
    emb = gpu_embedding(cache, CAPTION)
    backend.vae.requires_grad_(False)
    model = backend.model
    theta = model.unilora_theta_d['default']
    if [id(p) for p in model.parameters() if p.requires_grad] != [id(theta)]:
        raise ValueError('Expected one trainable QKVO vector')
    model.enable_gradient_checkpointing()
    initial = theta.detach().clone()
    references = {}
    source_ids = {s['id'] for s in manifest['sources']}
    source_hashes = {s['sha256'] for s in manifest['sources']}
    with torch.no_grad():
        for style in styles:
            refs = style['refs']
            if not refs or any(ref['source_id'] in source_ids or ref['sha256'] in source_hashes for ref in refs):
                raise ValueError(f"Invalid cross-content references for {style['id']}")
            signatures = [style_signature(rgb_tensor(verified_image(root, ref).resize(
                (256,256), Image.Resampling.LANCZOS))) for ref in refs]
            references[style['id']] = tuple(torch.stack(parts).mean(0) for parts in zip(*signatures))
    for source in sources:
        scene = source['id']
        photo = verified_image(root, source)
        w0,h0 = photo.size
        w,h = [max(64,16*round(args.side * dim / max(w0,h0) / 16)) for dim in (w0,h0)]
        photo = photo.resize((w,h), Image.Resampling.LANCZOS)
        header = dict(settings, width=w,height=h,source_width=w0,source_height=h0)
        noise,t = strict.fixed_input(backend, header, torch)
        folder = args.out / scene
        folder.mkdir(parents=True,exist_ok=True)
        with torch.no_grad():
            target = backend.encode_image(photo).float()
            source_features = content_features(rgb_tensor(photo))
            theta.copy_(initial)
        teacher_base = frozen_prediction(native, backend, noise, t,
                                         gpu_embedding(cache, neutral_prompts[scene]))
        model.train()
        opt = torch.optim.AdamW([theta], lr=.01, weight_decay=1e-4)
        for _ in range(args.warmup):
            opt.zero_grad(set_to_none=True)
            z = noise.float()-backend.predict(noise,t,emb)
            F.mse_loss(z,target).backward()
            opt.step()
        base = theta.detach().clone()
        print('warmup complete', scene, flush=True)
        for style in styles:
            name = style['id']
            dest = folder / f'{name}.vup'
            receipt = dest.with_suffix('.json')
            metadata = dict(source_sha256=source['sha256'], style=name, scene=scene, refs=style['refs'],
                            side=args.side, warmup=args.warmup, updates=args.updates, pixel_every=args.pixel_every,
                            style_weight=STYLE_WEIGHT, code_sha256=strict.sha(Path(__file__)),
                            base_code_sha256=strict.sha(Path(route3.__file__)),
                            prompts_sha256=strict.sha(args.prompts),
                            neutral_prompt=neutral_prompts[scene],
                            styled_prompt=styled_prompts[scene,name],
                            semantic_weight=args.semantic_weight, semantic_scale=args.semantic_scale)
            if receipt.is_file():
                saved = json.loads(receipt.read_text(encoding='utf-8'))
                if any(saved.get(k) != v for k,v in metadata.items()) or saved['packet_sha256'] != strict.sha(dest):
                    raise ValueError(f'Conflicting receipt {receipt}')
                continue
            residual = frozen_prediction(native, backend, noise, t,
                                         gpu_embedding(cache, styled_prompts[scene,name])) - teacher_base
            rms = residual.square().mean().sqrt()
            if not torch.isfinite(rms) or rms <= 0:
                raise FloatingPointError(f'Invalid frozen Qwen residual for {scene}/{name}')
            # The velocity residual has opposite sign in the Euler endpoint.
            shift = residual * (args.semantic_scale / rms).clamp(max=1)
            semantic_target = target - shift
            ref = references[name]
            with torch.no_grad():
                theta.copy_(base)
            opt = torch.optim.AdamW([theta], lr=.004, weight_decay=1e-4)
            candidates = []
            best = float('inf')
            trial = dest.with_suffix('.candidate')
            for step in range(1,args.updates+1):
                model.train()
                opt.zero_grad(set_to_none=True)
                z = noise.float()-backend.predict(noise,t,emb)
                if step % args.pixel_every == 0 or step == 1:
                    endpoint = z.detach().requires_grad_(True)
                    pixels = decoded_pixels(backend, endpoint, h,w)
                    sty,con,_ = pixel_losses(pixels,ref,source_features)
                    grad, = torch.autograd.grad(STYLE_WEIGHT*sty + .30*con, endpoint)
                    guidance = (z * grad).sum()
                else:
                    guidance = 0.
                loss = (.13 * F.mse_loss(z,target) + guidance
                        + args.semantic_weight * F.mse_loss(z, semantic_target))
                loss.backward()
                if not torch.isfinite(torch.nn.utils.clip_grad_norm_([theta],1.)):
                    raise FloatingPointError(f'{scene}/{name} {step}')
                opt.step()
                if step not in {max(1,args.updates//2),args.updates}:
                    continue
                theta_fp = theta.detach().clone()
                trial.unlink(missing_ok=True)
                write(trial, theta_fp.cpu().float().numpy(), **header)
                packet_header,quantized,packet = read(trial)
                with torch.no_grad():
                    theta.copy_(torch.from_numpy(quantized))
                image = strict.render_current(backend,emb,noise,t,packet_header,torch)
                with torch.no_grad():
                    theta.copy_(theta_fp)
                    sty,con,parts = pixel_losses(rgb_tensor(image),ref,source_features)
                    score = float(sty + .65*con)
                row = dict(step=step, score=score, style=float(sty), content=float(con),
                           gram=float(parts[0]), color=float(parts[1]), texture=float(parts[2]),
                           packet_sha256=packet['sha256'])
                candidates.append(row)
                if score < best:
                    best = score
                    trial.replace(dest)
                    selected = dict(row,rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())
                trial.unlink(missing_ok=True)
            strict.atomic_json(receipt, dict(**metadata, selected=selected, candidates=candidates,
                                             packet_sha256=selected['packet_sha256'],
                                             teacher_residual_rms=float(rms),
                                             applied_endpoint_shift_rms=float(shift.square().mean().sqrt())))
            print(scene, name, selected, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest',type=Path,default=Path('input/manifest.json'))
    cli.add_argument('--out',type=Path,default=Path('out/route3_semantic'))
    cli.add_argument('--prompts',type=Path,default=Path('input/style_prompts.json'))
    cli.add_argument('--semantic-weight',type=float,default=.30)
    cli.add_argument('--semantic-scale',type=float,default=.40,
                     help='Maximum RMS of the sender-only semantic shift in the Euler endpoint')
    cli.add_argument('--side',type=int,default=384)
    cli.add_argument('--warmup',type=int,default=72)
    cli.add_argument('--updates',type=int,default=18)
    cli.add_argument('--pixel-every',type=int,default=2)
    cli.add_argument('--sources',nargs='+')
    cli.add_argument('--styles',nargs='+')
    cli.add_argument('--decode-only',action='store_true')
    cli.add_argument('--train-only',action='store_true',help=argparse.SUPPRESS)
    args = cli.parse_args()
    if min(args.side,args.warmup,args.updates,args.pixel_every) < 1:
        cli.error('Training settings must be positive')
    if not (0 < args.semantic_weight <= 5 and 0 < args.semantic_scale <= 5):
        cli.error('Semantic weight and shift cap must be in (0, 5]')
    if args.decode_only:
        route3.replay(args.out)
        return
    if args.train_only:
        train(args)
        return
    script = str(Path(__file__).resolve())
    subprocess.run([sys.executable, '-u', script, *sys.argv[1:], '--train-only'], check=True)
    subprocess.run([sys.executable, '-u', script, '--decode-only',
                    '--out', str(args.out)], check=True)
    rows = json.loads((args.out/'receiver.json').read_text())
    for path,row in rows.items():
        sender = json.loads((args.out/path).with_suffix('.json').read_text(encoding='utf-8'))
        same = row['rgb_sha256'] == sender['selected']['rgb_sha256']
        if not same or row['packet_sha256'] != sender['packet_sha256']:
            raise RuntimeError(f'Sender/independent receiver mismatch: {path}')
        row['sender_rgb_match'] = same
    strict.atomic_json(args.out/'receiver.json', rows)


if __name__ == '__main__':
    main()
