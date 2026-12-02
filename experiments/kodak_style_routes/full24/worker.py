"""Run the frozen route 4 recipe in two batches to preserve Kodak scene orientation."""
import json
import subprocess
import sys
from pathlib import Path


def main():
    manifest = json.loads(Path('input/manifest.json').read_bytes())
    reused = {'kodim03', 'kodim13', 'kodim23'}
    for landscape in (False, True):
        scenes = [s['id'] for s in manifest['sources']
                  if s['id'] not in reused and (s['width'] > s['height']) == landscape]
        width, height = (576, 384) if landscape else (384, 576)
        print('Starting', width, height, *scenes, flush=True)
        subprocess.run([sys.executable, '-u', 'route4.py', '--input', 'input', '--out', 'out/full24_baseline',
                        '--sources', *scenes, '--style-text', '--sigma', '.62', '--steps', '18',
                        '--width', str(width), '--height', str(height), '--cfg', '2.8',
                        '--content-gain', '1', '--style-gain', '3', '--seed', '42',
                        '--controls', 'none', '--resume'], check=True)


if __name__ == '__main__':
    main()
