"""Cloud worker. Inputs are canonical RGB PNGs named by frozen case ID."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
INPUT = HERE/'targets'
OUT = HERE/'decoded'


def record(image, method, setting, stream, frame):
    assert frame.size == image.size
    dest = stream.with_suffix('.png')
    frame.save(dest)
    stream.with_suffix('.json').write_text(json.dumps(dict(
        method=method, setting=setting, bytes=stream.stat().st_size,
        bpp=8*stream.stat().st_size/(image.width*image.height),
        sha256=hashlib.sha256(stream.read_bytes()).hexdigest(), width=image.width,height=image.height)))


def vvc(path):
    import av
    directory = OUT/path.stem
    directory.mkdir(parents=True,exist_ok=True)
    image = Image.open(path).convert('RGB')
    yuv = av.VideoFrame.from_image(image).reformat(format='yuv420p',dst_colorspace='ITU709')
    raw = directory/'input.yuv'
    raw.write_bytes(yuv.to_ndarray().tobytes())
    budgets=json.loads((HERE/'budgets.json').read_text())[path.stem]
    rates={}
    def encode(qp):
        stream = directory/f'vvc-{qp}.266'
        if not stream.with_suffix('.json').exists():
            subprocess.run(['vvencapp','-i',str(raw),'-s',f'{image.width}x{image.height}','-r','1','-f','1',
                            '-q',str(qp),'--preset','medium','-t','2','-o',str(stream)],check=True,stdout=subprocess.DEVNULL)
            with av.open(str(stream),format='vvc') as container:
                frame=next(container.decode(video=0)).reformat(format='rgb24',src_colorspace='ITU709').to_image()
            record(image,'VVC',qp,stream,frame)
        rates[qp]=json.loads(stream.with_suffix('.json').read_text())['bpp']
    for qp in [22,27,32,37,42]:
        encode(qp)
    for target in budgets:
        for _ in range(12):
            best=min(rates,key=lambda q:abs(rates[q]-target))
            if abs(rates[best]/target-1)<=.05:
                break
            q=best+(1 if rates[best]>target else -1)
            if q in rates or not 1<=q<=63:
                break
            encode(q)
    raw.unlink()


def learned(paths):
    import torch
    import torch.nn.functional as F
    from compressai.zoo import bmshj2018_hyperprior
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with torch.inference_mode():
        for quality in range(1,9):
            model=bmshj2018_hyperprior(quality=quality,metric='mse',pretrained=True).eval().to(device)
            for path in paths:
                image=Image.open(path).convert('RGB')
                directory=OUT/path.stem
                directory.mkdir(parents=True,exist_ok=True)
                stream=directory/f'hyperprior-{quality}.bin'
                if stream.with_suffix('.json').exists():
                    continue
                x=torch.from_numpy(np.array(image)).permute(2,0,1).unsqueeze(0).to(device).float()/255
                h,w=x.shape[-2:]
                code=model.compress(F.pad(x,(0,(-w)%64,0,(-h)%64)))
                y,z=[group[0] for group in code['strings']]
                header=struct.Struct('>4sBIIIII')
                stream.write_bytes(header.pack(b'BHP1',quality,w,h,*code['shape'],len(y))+y+z)
                data=stream.read_bytes()
                magic,q,w,h,sy,sx,n=header.unpack(data[:header.size])
                assert (magic,q)==(b'BHP1',quality)
                body=data[header.size:]
                xhat=model.decompress([[body[:n]],[body[n:]]],(sy,sx))['x_hat'][0,:,:h,:w]
                frame=Image.fromarray(xhat.clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy())
                record(image,'bmshj2018-hyperprior',quality,stream,frame)
            print('finished quality',quality,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['vvc','learned'])
    args=parser.parse_args()
    paths=sorted(INPUT.glob('*.png'))
    assert len(paths)==51
    if args.mode=='vvc':
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(vvc,paths))
    else:
        learned(paths)
