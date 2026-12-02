from pathlib import Path
from PIL import Image, ImageDraw
import csv
root=Path.cwd()
out=root/'results/A2-codec-demo/phase1'
rows=[r for path in (out.parent/'baselines').glob('*.csv') for r in csv.DictReader(path.open(encoding='utf-8-sig'))]
sheet=Image.new('RGB',(4*275,4*178),'white')
d=ImageDraw.Draw(sheet)
for i,(source,target) in enumerate([(s,t) for s in ('kodim13','kodim23') for t in (.030805,.675156)]):
    paths=[('Source',root/f'experiments/kodak_style_routes/full24/input/sources/{source}.png')]
    for codec in ('vtm_yuv444','mbt2018','cheng2020-anchor'):
        group=[r for r in rows if r['rel_id']==source and r['codec']==codec]
        if not group:continue
        r=min(group,key=lambda r:abs(float(r['bpp'])-target))
        paths.append((f"{codec} {r['setting']} {float(r['bpp']):.4f}",root/r['decoded_path']))
    for j,(label,path) in enumerate(paths):
        with Image.open(path) as im:
            box=(225,280,485,435) if source=='kodim13' else (85,130,345,285)
            sheet.paste(im.crop(box),(275*j,i*178))
        d.text((275*j,i*178+157),label,fill='black')
sheet.save(out/'visual-codecs.png')
