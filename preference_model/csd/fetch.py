"""Pinned, bounded CSD-only downloads using the project's resumable range downloader."""
import json
from pathlib import Path
import requests
from ..data import download, digest, write_json

ROOT=Path('work/models/preferences/csd-vit-l')
REVISION='5bc26a6fb0487f3f00a2a7313135103a005b1b67'
SIZE=2438228893
SHA256='40e92fad63a361b8136100cd234c42d401ef9b34ff1748234318929ebcc7e7a1'


def validate_inventory(info):
    files={r['rfilename']:r for r in info['siblings']}
    if info['sha']!=REVISION or info.get('cardData',{}).get('license')!='cc-by-4.0':
        raise ValueError('Unexpected model revision or license')
    f=files['pytorch_model.bin']
    if f['size']!=SIZE or f['lfs']['sha256']!=SHA256 or SIZE+files['config.json']['size']>3_000_000_000:
        raise ValueError('Unexpected weight identity or size budget')
    return files


def run():
    api=f'https://huggingface.co/api/models/tomg-group-umd/CSD-ViT-L/revision/{REVISION}?blobs=true'
    response=requests.get(api,timeout=40);response.raise_for_status();info=response.json()
    files=validate_inventory(info)
    ROOT.mkdir(parents=True,exist_ok=True)
    write_json(ROOT/'inventory.json',info)
    for name in ['config.json','pytorch_model.bin']:
        f=files[name]
        download(f'https://huggingface.co/tomg-group-umd/CSD-ViT-L/resolve/{REVISION}/{name}',
                 ROOT/name,sha=SHA256 if name.endswith('.bin') else None,expected_size=f['size'])
    write_json(ROOT/'provenance.json',{'model':'tomg-group-umd/CSD-ViT-L','revision':REVISION,
        'model_license':'CC-BY-4.0','code_license':'MIT (learn2phoenix/CSD)',
        'model_card':'https://huggingface.co/tomg-group-umd/CSD-ViT-L',
        'code':'https://github.com/learn2phoenix/CSD','downloaded_bytes':sum((ROOT/n).stat().st_size for n in ['config.json','pytorch_model.bin']),
        'files':{n:{'size':(ROOT/n).stat().st_size,'sha256':digest(ROOT/n)} for n in ['config.json','pytorch_model.bin']}})
    print('CSD download verified',flush=True)


if __name__=='__main__':run()
