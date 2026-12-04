"""Score image/reference pairs with a selected FR R02 content head and its frozen R01 base."""
import argparse
import csv
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

from fr_content import load_base, load_head, predict_batch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'style-topiq-r01-training'))
from topiq_data import STYLES
from topiq_predict import read_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'base', 'head', 'asset-root', 'input', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        parser.error('Provide a positive batch size and a new output file')
    fields, rows = read_inputs(args.input, args.asset_root.resolve(), 'fr', STYLES)
    base = load_base(args.repo, args.base, args.device)
    head, alpha = load_head(args.head, args.base, args.device)
    from preference_model.omni22.topiq import image_tensor

    fields += ['content_prediction', *('prediction_' + label for label in STYLES)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=args.output.parent,
                            prefix='.fr-predict-', delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for offset in range(0, len(rows), args.batch_size):
                batch = rows[offset:offset + args.batch_size]
                target, reference = (torch.stack([image_tensor(paths[i], 256) for _, paths in batch])
                                     .to(args.device) for i in (0, 1))
                values = predict_batch(base, head, target, reference, alpha)
                for (row, _), content, scores in zip(batch, values['content'].tolist(),
                                                      values['calibrated'].tolist(), strict=True):
                    row = dict(row, content_prediction=content)
                    row.update(zip(fields[-len(STYLES):], scores, strict=True))
                    writer.writerow(row)
            stream.close()
            os.link(temp, args.output)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
