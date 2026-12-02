"""Recover exact VAA receiver outputs for locally regenerated, byte-identical packets."""
from pathlib import Path
import hashlib
import json
import shutil

from PIL import Image

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / 'results/omni22/spatial-sender/qwen/joint-kodak24-rx/receive'
OUT = HERE / 'out/route1'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    manifest = json.loads((HERE / 'input/manifest.json').read_bytes())
    for source in manifest['sources']:
        for style in manifest['styles']:
            packet = OUT / source['id'] / (style['id'] + '.vaw')
            key = digest(packet.read_bytes())
            record = json.loads((ARCHIVE / (key + '.json')).read_bytes())
            src = ARCHIVE / (key + '.png')
            with Image.open(src) as im:
                rgb_hash = digest(im.convert('RGB').tobytes())
            if (record['packet_sha256'], record['png_sha256'], record['rgb_sha256']) != (
                    key, digest(src.read_bytes()), rgb_hash):
                raise ValueError(packet)
            shutil.copyfile(src, packet.with_suffix('.png'))
            record.update(provenance='archived receiver output verified against newly encoded packet',
                          source=source['id'], style=style['id'], archive=src.relative_to(HERE.parents[1]).as_posix())
            packet.with_suffix('.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print('Verified', len(manifest['sources']) * len(manifest['styles']), 'packet / PNG / RGB triples')


if __name__ == '__main__':
    main()
