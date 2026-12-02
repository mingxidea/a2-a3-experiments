"""Measure target style agreement on independently decoded A2 editions."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch

if __package__:
    from .measure_phase1 import ROOT, FROZEN, rows, sha
else:
    from measure_phase1 import ROOT, FROZEN, rows, sha
sys.path.insert(0,str(ROOT))
from experiments.kodak_style_routes.native22.wire import STYLES
from style_condition.encoders import load_encoder


def similarity_scorer(root=ROOT):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    model=load_encoder('csd',device)
    with np.load(root/'results/codec-demo/centers.npz') as centers:
        mat=np.stack([centers[s] for s in STYLES])
    if not np.allclose(np.linalg.norm(mat,axis=1),1):
        raise ValueError('Frozen CSD centers are not unit normalized')

    def similarities(paths):
        images=[]
        for path in paths:
            with Image.open(path) as im:
                images.append(im.convert('RGB'))
        return model(images) @ mat.T

    return similarities


def target_result(similarity, style):
    similarity=np.asarray(similarity)
    target=STYLES.index(style)
    return (float(similarity[target]), 1 + int(np.count_nonzero(similarity > similarity[target])),
            STYLES[int(np.argmax(similarity))])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, help='Track B baseline CSV containing source_path, decoded_path and bitstream_path')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    frozen={r['output_sha256']:r for r in rows(FROZEN/'per-image.csv')}
    if args.manifest:
        data=[r for r in rows(args.manifest) if r['track']=='B']
    else:
        data=[]
        for directory,codec in [('vvc','VVenC_420'),('compressai_run','bmshj2018-hyperprior')]:
            for r in rows(ROOT/f'experiments/a2_codec_compare/{directory}/scores.csv'):
                data.append(dict(source_path=f"results/A2/outputs/{r['source']}/{r['style']}.png",
                    decoded_path=r['image'],bitstream_path=r['stream'],bitstream_bytes=r['bytes'],bpp=r['bpp'],
                    setting=r['setting'], codec=codec, track='B-legacy'))
    if not data:
        raise ValueError('Empty edition inventory')
    similarities=similarity_scorer()
    originals={}
    # Check that published uncompressed editions reproduce the frozen CSD protocol.
    for path in sorted(set(r['source_path'] for r in data)):
        digest=sha(ROOT/path)
        frozen_row=frozen[digest]
        sim=similarities([ROOT/path])[0]
        csd,rank,_=target_result(sim,frozen_row['style'])
        assert rank==int(frozen_row['target_rank'])
        assert abs(csd-float(frozen_row['csd']))<0.002
        originals[path]=frozen_row
    records=[]
    for i in range(0,len(data),4):
        batch=data[i:i+4]
        for row,sim in zip(batch,similarities([ROOT/r['decoded_path'] for r in batch])):
            r=originals[row['source_path']]
            csd,rank,predicted=target_result(sim,r['style'])
            size=(ROOT/row['bitstream_path']).stat().st_size
            assert size==int(row['bitstream_bytes']) and abs(size*8/393216-float(row['bpp']))<1e-6
            digest=sha(ROOT/row['decoded_path'])
            if row.get('sha256'):
                assert digest==row['sha256']
            records.append(dict(codec=row['codec'],track=row['track'],source=r['source'],style=r['style'],
                setting=row['setting'],bpp=row['bpp'],bitstream_bytes=size,csd=csd,
                target_rank=rank, predicted_style=predicted,
                frozen_csd=r['csd'],frozen_rank=r['target_rank'],source_sha256=r['output_sha256'],
                decoded_sha256=digest,decoded_path=row['decoded_path'],bitstream_path=row['bitstream_path']))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(args.output)
    print('Validated frozen editions',len(originals),'measured decodes',len(records))

if __name__=='__main__':
    main()
