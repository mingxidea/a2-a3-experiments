"""Deploy the Kodak24 batch, reattach after disconnects, and retrieve completed scenes."""
import hashlib
import argparse
import io
import json
from pathlib import Path
import shlex
import sys
import time
import zipfile

import paramiko

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import remote
from route4_verify import verify

REUSED = {'kodim03', 'kodim13', 'kodim23'}


def checked(path, source, style, prompts, content_hash, settings):
    r = verify(path)
    dims = [576,384] if source['width'] > source['height'] else [384,576]
    expected = dict(arm='both', source_id=source['id'], style_id=style['id'],
                    content_sha256=content_hash, style_sha256=style['bank_sha256'],
                    anchor_sha256=source['sha256'], caption=source['caption'],
                    positive_prompt=prompts[style['id']]+' '+source['caption'], cfg=settings['cfg'],
                    content_gain=1, style_gain=settings['style_gain'], sigma=settings['sigma'], layers=240, seed=42,
                    denoise_steps=settings['steps'], output_size=dims, sampler='linear flow Euler')
    if any(r.get(k) != v for k,v in expected.items()):
        raise ValueError(f'Unexpected generation settings in {path}')


def deployment(arm):
    files = {'worker.py': HERE/('worker.py' if arm=='baseline' else 'adaptive_worker.py'), 'route4.py': PARENT/'route4.py',
             'gpu_queue.py': PARENT/'gpu_queue.py', 'archive_outputs.py': PARENT/'archive_outputs.py',
             'runtime.json': PARENT.parents[1]/'runtime.json'}
    if arm=='adaptive':
        files['recipes.json']=HERE/'recipes.json'
    for f in (PARENT.parents[1]/'style_condition').glob('*.py'):
        files['style_condition/'+f.name] = f
    for f in (HERE/'input').rglob('*'):
        if f.is_file() and 'refs' not in f.relative_to(HERE).parts:
            files[f.relative_to(HERE).as_posix()] = f
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, path in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name, (2026,1,1,0,0,0)), path.read_bytes(),
                       compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    return buf.getvalue()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=['baseline','adaptive'])
    arm=parser.parse_args().arm
    name='full24_'+arm
    out=PARENT/'out'/name
    remote_dir=remote.ROOT+'/'+name
    recipes=json.loads((HERE/'recipes.json').read_bytes()) if arm=='adaptive' else None
    manifest = json.loads((HERE/'input/manifest.json').read_bytes())
    sources = {s['id']:s for s in manifest['sources']}
    styles = manifest['styles']
    if set(sources) != {f'kodim{i:02}' for i in range(1,25)} or len({s['id'] for s in styles}) != 22:
        raise ValueError('Expected 24 original scenes and 22 styles')
    prompts = json.loads((HERE/'input/style_prompts.json').read_bytes())
    complete = set()
    def verify_scene(key):
        content = remote.link.digest(HERE/'input/content'/f'{key}.vup')
        for s in styles:
            settings=recipes[key][s['id']] if recipes else dict(cfg=2.8,sigma=.62,steps=18,style_gain=3)
            checked(out/key/(s['id']+'.png'),sources[key],s,prompts,content,settings)
    for key in sources:
        if all((out/key/(s['id']+'.json')).exists() for s in styles):
            verify_scene(key)
            complete.add(key)
    if arm=='baseline' and not REUSED.issubset(complete):
        raise ValueError('Three shared baseline scenes must be verified before launch')
    print('Locally verified',len(complete)*22,'/ 528',flush=True)
    if len(complete)==24:
        return
    bundle = deployment(arm)
    bundle_hash = hashlib.sha256(bundle).hexdigest()
    with remote.link.connect() as tr, paramiko.SFTPClient.from_transport(tr, window_size=16*2**20) as sftp:
        remote.link.execute(tr,'mkdir -p '+remote_dir)
        def execute(cmd):
            return remote.link.execute(tr,'cd '+remote_dir+' && '+cmd)
        old = execute('if test -f deployed.sha256; then cat deployed.sha256; fi').strip()
        if old != bundle_hash:
            if old:
                raise RuntimeError('A different deployment occupies the batch directory')
            sftp.putfo(io.BytesIO(bundle), remote_dir+'/deployment.part')
            if execute('sha256sum deployment.part').split()[0] != bundle_hash:
                raise IOError('Incomplete deployment upload')
            execute(remote.PY+' -m zipfile -e deployment.part . && mkdir -p out/'+name+' && echo '+bundle_hash+' > deployed.sha256')
        running = execute('if test -f job.pid && kill -0 "$(cat job.pid)" 2>/dev/null && ! test -f job.exit; then echo active; fi').strip()
        previous = execute('if test -f job.exit; then cat job.exit; fi').strip()
        if not running and previous != '0':
            env = 'export VAA_CODE_ROOT="$PWD" PYTHONPATH="$PWD:/root/cloud-storage/week-20261124/endpoint-round-a-24041aa3/code" HF_HUB_DISABLE_PROGRESS_BARS=1; '
            job = env+remote.PY+' -u gpu_queue.py --managed --lock ../.gpu.lock -- '+remote.PY+' -u worker.py; echo $? > job.exit'
            launcher = 'rm -f job.exit; nohup bash -c '+shlex.quote(job)+' > job.log 2>&1 </dev/null & echo $! > job.pid'
            execute('bash -c '+shlex.quote(launcher))
        last = None
        while True:
            raw = execute("find out/"+name+" -name '*.json'; echo EXIT; if test -f job.exit; then cat job.exit; fi")
            receipts, _, exitcode = raw.partition('EXIT')
            counts = {}
            for f in receipts.splitlines():
                key = Path(f).parent.name
                counts[key] = counts.get(key,0)+1
            state = (66 if arm=='baseline' else 0) + sum(counts.values())
            if state != last:
                print('Rendered or reused',state,'/ 528',flush=True)
                last = state
            for key in sorted(sources.keys()-complete):
                if counts.get(key) != len(styles):
                    continue
                archive = key+'.zip'
                execute(remote.PY+' archive_outputs.py out/'+name+'/'+key+' '+archive)
                tmp = HERE/(arm+'-'+archive+'.part')
                sftp.get(remote_dir+'/'+archive,str(tmp))
                if remote.link.digest(tmp)!=execute('sha256sum '+archive).split()[0]:
                    raise IOError('Output download mismatch '+key)
                with zipfile.ZipFile(tmp) as z:
                    wanted = {f'{name}/{key}/{s["id"]}.{ext}' for s in styles for ext in ('json','png','zip')}
                    if set(z.namelist()) != wanted or len(z.namelist()) != len(wanted):
                        raise ValueError('Unexpected files in '+archive)
                    z.extractall(out.parent)
                verify_scene(key)
                complete.add(key)
                tmp.unlink()
                print('Downloaded and verified',key,len(complete)*22,'/ 528',flush=True)
            if exitcode.strip():
                if exitcode.strip() != '0' or len(complete)!=24:
                    raise RuntimeError(execute('tail -c 5000 job.log')+f'\nVerified {len(complete)} scenes')
                break
            time.sleep(20)


if __name__=='__main__':
    main()
