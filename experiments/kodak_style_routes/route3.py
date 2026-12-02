"""Train and independently replay one native VAA vector per Kodak scene/style."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

for parent in (Path(__file__).resolve().parent,
               Path('/root/cloud-storage/vaa-only-face-20261126/guided'),
               Path(__file__).resolve().parents[2] / 'work/vaa-three-1125/strict'):
    if (parent / 'native_strict.py').is_file():
        sys.path.insert(0, str(parent))
        break

import native_strict as strict

CAPTION = 'An image.'
VECTOR_SIZE = 524288
GRAM_WEIGHT = 1.
COLOR_WEIGHT = 1.
TEXTURE_WEIGHT = .65
STYLE_WEIGHT = 1.25


def rgb_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1


def luma(rgb):
    return (rgb * rgb.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)


def style_signature(rgb):
    rgb = rgb.clamp(-1, 1)
    pool = lambda x: F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    gray = luma(rgb)
    fine = gray - pool(gray)
    dx = F.pad(gray[..., 1:] - gray[..., :-1], (0, 1))
    dy = F.pad(gray[..., 1:, :] - gray[..., :-1, :], (0, 0, 0, 1))
    features = torch.cat((rgb, rgb - pool(rgb), 2 * fine, dx, dy, dx.abs(), dy.abs()), 1)
    grams = []
    for scale in (1, 2, 4):
        response = (features if scale == 1 else F.avg_pool2d(features, scale)).flatten(2)
        grams.append(response @ response.transpose(1, 2) / response.shape[-1])
    flat = rgb.flatten(2)
    color = torch.cat((flat.mean(2), (flat.var(2, unbiased=False) + 1e-6).sqrt()), 1)
    levels = [gray, F.avg_pool2d(gray, 2), F.avg_pool2d(gray, 4)]
    texture = torch.stack([(level-pool(level)).abs().mean() for level in levels])
    return torch.stack(grams), color, texture


def style_losses(observed, reference):
    gram, color, texture = [(a-b).abs().mean() for a, b in zip(observed, reference)]
    return 4 * gram, color, 4 * texture


def content_features(rgb):
    gray = F.adaptive_avg_pool2d(luma(rgb), (32,32))
    gray = gray - gray.mean((2,3), keepdim=True)
    return gray / (gray.square().mean((2,3), keepdim=True) + .015).sqrt()


def pixel_losses(rgb, ref, source):
    gram, color, texture = style_losses(style_signature(rgb), ref)
    style = GRAM_WEIGHT * gram + COLOR_WEIGHT * color + TEXTURE_WEIGHT * texture
    content = (content_features(rgb) - source).abs().mean()
    return style, content, (gram, color, texture)


def decoded_pixels(backend, packed, h, w):
    z = backend.pipe._unpack_latents(packed.to(backend.dtype), h, w, backend.pipe.vae_scale_factor)
    mean = z.new_tensor(backend.vae.config.latents_mean).reshape(1,-1,1,1,1)
    std = z.new_tensor(backend.vae.config.latents_std).reshape(1,-1,1,1,1)
    return backend.vae.decode(z * std + mean, return_dict=False)[0][:,:,0].float()


def verified_image(root, row):
    path = root / row['path']
    if strict.sha(path) != row['sha256']:
        raise ValueError(f'Image checksum mismatch: {path}')
    with Image.open(path) as image:
        return image.convert('RGB')


def replay(out):
    allowed = {'.vup'}
    def audit(event, values):
        if event == 'open' and isinstance(values[0], (str,bytes)):
            path = Path(os.fsdecode(values[0]))
            image_types = {'.png','.jpg','.jpeg','.webp','.bmp','.tif','.npz'}
            training_input = 'input' in path.parts and path.suffix.lower() not in allowed
            if (training_input or path.suffix.lower() in image_types) and not (values[2] & os.O_WRONLY):
                raise RuntimeError(f'Receiver attempted to open a sender input: {path}')
    sys.addaudithook(audit)
    native, read, _ = strict.get_modules()
    packets = sorted(out.glob('kodim*/*.vup'))
    if not packets:
        raise ValueError('No packets to replay')
    first, _, _ = read(packets[0])
    backend, emb = strict.get_backend(native, first)
    theta = backend.model.unilora_theta_d['default']
    profile = dict(shared_model=strict.profile_id(native), bits=8, size=VECTOR_SIZE,
                   rank=8, projection_seed=0, seed=strict.SEED, denoise_steps=1, caption=CAPTION)
    rows = {}
    for name in packets:
        header, vector, packet = read(name)
        if any(header[k] != v for k,v in profile.items()):
            raise ValueError(f'Unexpected packet profile: {name}')
        with torch.no_grad():
            theta.copy_(torch.from_numpy(vector))
        noise,t = strict.fixed_input(backend, header, torch)
        image = strict.render_current(backend, emb, noise, t, header, torch)
        dst = name.with_suffix('.png')
        temp = dst.with_suffix('.partial')
        buffer = BytesIO()
        image.save(buffer, format='PNG')
        png = buffer.getvalue()
        temp.write_bytes(png)
        temp.replace(dst)
        rows[name.relative_to(out).as_posix()] = dict(
            packet_sha256=packet['sha256'], rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            png_sha256=hashlib.sha256(png).hexdigest(), bytes=name.stat().st_size)
        print('decoded', name, flush=True)
    strict.atomic_json(out/'receiver.json', rows)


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
    backend, emb = strict.get_backend(native, dict(settings, size=VECTOR_SIZE))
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
                            style_weight=STYLE_WEIGHT, code_sha256=strict.sha(Path(__file__)))
            if receipt.is_file():
                saved = json.loads(receipt.read_text(encoding='utf-8'))
                if any(saved.get(k) != v for k,v in metadata.items()) or saved['packet_sha256'] != strict.sha(dest):
                    raise ValueError(f'Conflicting receipt {receipt}')
                continue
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
                loss = .13 * F.mse_loss(z,target) + guidance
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
                                             packet_sha256=selected['packet_sha256']))
            print(scene, name, selected, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest',type=Path,default=Path('input/manifest.json'))
    cli.add_argument('--out',type=Path,default=Path('out/route3'))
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
    if args.decode_only:
        replay(args.out)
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
