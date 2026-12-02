"""Create and decode measured receiver inputs, with an installed or on-demand style bank."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

STYLES = '3D_Chibi American_Cartoon Chinese_Ink Clay_Toy Fabric Ghibli Irasutoya Jojo LEGO Line Macaron Oil_Painting Origami Paper_Cutting Picasso Pixel Poly Pop_Art Rick_Morty Snoopy Van_Gogh Vector'.split()
SOURCES = tuple('kodim%02d'%i for i in range(1,25))
PREFIX = struct.Struct('>BI')


def frame(kind, payload):
    return PREFIX.pack(kind,len(payload)) + payload


def unpack(path):
    data=path.read_bytes()
    offset=0
    while offset<len(data):
        kind,n=PREFIX.unpack_from(data,offset)
        offset+=PREFIX.size
        if offset+n>len(data) or kind not in (1,2,3):
            raise ValueError(path)
        yield kind,data[offset:offset+n]
        offset+=n


def main(input_dir,root):
    from style_condition.phase2_packet import read_packet
    rx=root/'received'
    for sub in ('bank','content'):
        (rx/sub).mkdir(parents=True,exist_ok=True)
    registry=json.loads((input_dir/'manifest.json').read_bytes())
    expected={r['id']:r['bank_sha256'] for r in registry['styles']}
    assert set(expected)==set(STYLES)
    prompts=json.loads((input_dir/'style_prompts.json').read_bytes())
    (rx/'style_prompts.json').write_text(json.dumps({s:prompts[s] for s in STYLES}))
    rows=[]; sources=[]; styles=[]
    for source in SOURCES:
        folder=root/'streams'/source
        folder.mkdir(parents=True,exist_ok=True)
        content=(input_dir/'content'/(source+'.vup')).read_bytes()
        base=frame(1,content)
        cold_bank=bytearray()
        requests=bytearray()
        for i,style in enumerate(STYLES):
            vector=(input_dir/'bank'/(style+'.vup')).read_bytes()
            assert hashlib.sha256(vector).hexdigest()==expected[style]
            addon=frame(2,vector)
            req=frame(3,bytes([i]))
            paths=[]
            for mode,blob in [('installed',base+req),('first-use',base+addon+req)]:
                p=folder/(style+'.'+mode+'.bin');p.write_bytes(blob);paths.append(p)
            (ct,c),(st,s),(rt,q)=unpack(paths[1])
            assert (ct,st,rt)==(1,2,3) and STYLES[q[0]]==style
            assert list(unpack(paths[0]))==[(1,c),(3,q)]
            source_path=rx/'content'/(source+'.vup')
            source_path.write_bytes(c)
            (rx/'bank'/(style+'.vup')).write_bytes(s)
            if i==0:
                meta,_,_=read_packet(source_path)
                w,h=meta['source_width'],meta['source_height']
                assert sorted((w,h))==[512,768]
                sources.append(dict(id=source,width=w,height=h,caption=meta['caption']))
                source_path.with_suffix('.json').write_text(json.dumps(dict(source_id=source,style_id='No_Style',packet_sha256=hashlib.sha256(c).hexdigest())))
            if source==SOURCES[0]:
                styles.append(dict(id=style,bank='bank/'+style+'.vup',bank_sha256=hashlib.sha256(s).hexdigest()))
            requests.extend(req);cold_bank.extend(addon)
            warm,cold=(p.stat().st_size for p in paths)
            rows.append(dict(source=source,style=style,content_vup_bytes=len(c),style_vup_bytes=len(s),request_bytes=len(req),
                             installed_bytes=warm,installed_bpp=8*warm/(w*h),first_use_bytes=cold,first_use_bpp=8*cold/(w*h)))
        for mode,blob in [('installed',base+requests),('first-use',base+cold_bank+requests)]:
            p=folder/('all22.'+mode+'.bin');p.write_bytes(blob)
            records=list(unpack(p))
            assert [v[0] for k,v in records if k==3]==list(range(22))
            assert [v for k,v in records if k==2]==([] if mode=='installed' else [(rx/'bank'/(s+'.vup')).read_bytes() for s in STYLES])
    (rx/'manifest.json').write_text(json.dumps(dict(sources=sources,styles=styles),indent=2))
    with (root/'rates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('decoded',len(rows),'cases',flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
