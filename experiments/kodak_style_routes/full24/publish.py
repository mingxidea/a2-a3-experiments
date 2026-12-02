"""Score complete matched scenes as they arrive, using the project's local evaluation environment."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE.parent/'out'


def main():
    manifest=json.loads((HERE/'input/manifest.json').read_bytes())
    keys=[s['id'] for s in manifest['sources']]
    styles=[s['id'] for s in manifest['styles']]
    table=HERE/'report/selection.csv'
    selected=set()
    if table.is_file():
        with table.open(encoding='utf-8-sig',newline='') as stream:
            paired={(r['source'],r['style']) for r in csv.DictReader(stream) if r['status']=='paired'}
        selected={s for s in keys if all((s,t) in paired and (OUT/'full24'/s/(t+'.png')).is_file() for t in styles)}
    while len(selected)<len(keys):
        ready=[]
        cutoff=time.time()-12
        for key in keys:
            if key in selected:
                continue
            files=[OUT/arm/key/(s+ext) for arm in ('full24_baseline','full24_adaptive')
                   for s in styles for ext in ('.png','.json','.zip')]
            if all(p.is_file() and p.stat().st_mtime<cutoff for p in files):
                ready.append(key)
        if ready:
            subprocess.run([sys.executable,'-B','-m','experiments.kodak_style_routes.full24.select_candidates',
                            '--sources',*ready],cwd=ROOT,check=True)
            selected.update(ready)
            print('Paired and selected',len(selected)*len(styles),'/ 528',flush=True)
        else:
            time.sleep(20)
    subprocess.run([sys.executable,'-B','-m','experiments.kodak_style_routes.full24.report'],cwd=ROOT,check=True)


if __name__=='__main__':
    main()
