"""Transfer verified project inputs and run one style route on the supplied GPU host."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from shlex import quote
import sys
import zipfile

import paramiko

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vaa_only_face_20261126/guided'))
import run_remote as link
link.HOST,link.PORT='gpu.example.invalid',63383
ROOT='/root/cloud-storage/kodak-style-routes-20261127'
PY='/root/miniconda3/envs/app/bin/python'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('inspect','route1','route3','route3_semantic','route4','status','restore-route1'))
    ap.add_argument('--args',nargs=argparse.REMAINDER,default=[])
    ap.add_argument('--extra',nargs='*',default=[])
    ap.add_argument('--fetch-only',action='store_true',help='Retrieve a completed result without rerunning')
    a=ap.parse_args()
    with link.connect() as tr:
        if a.mode=='inspect':
            print(link.execute(tr,'hostname; nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader; ls -A /root/cloud-storage; df -h /root/cloud-storage; ls -d /root/miniconda3/envs/*')); return
        cd='cd '+quote(ROOT)+' && '
        if a.mode=='status':
            check='for f in *.log; do echo "$f"; grep -aE "Error|unrecognized|Traceback|usage:" "$f" | tail -5; tail -c 350 "$f"; done; ps -eo pid,etime,stat,comm,args | grep -E "[p]ython -u (route|gpu_queue)" | cut -c1-180; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'
            print(link.execute(tr,cd+check));return
        link.execute(tr,'mkdir -p '+quote(ROOT))
        if a.mode=='restore-route1':
            root=HERE/'out/route1'
            manifest=json.loads((HERE/'input/manifest.json').read_bytes())
            ordered=[root/s['id']/(t['id']+'.png') for s in manifest['sources'] for t in manifest['styles']]
            with paramiko.SFTPClient.from_transport(tr,window_size=8*2**20) as sftp:
                for folder in {p.parent.name for p in ordered}:
                    link.execute(tr,cd+'mkdir -p '+quote('out/route1/'+folder))
                for png in ordered:
                    receipt=png.with_suffix('.json')
                    packet=png.with_suffix('.vaw')
                    record=json.loads(receipt.read_bytes())
                    if link.digest(png)!=record['png_sha256'] or link.digest(packet)!=record['packet_sha256']:
                        raise ValueError(png)
                    for path in (receipt,packet,png):
                        target=ROOT+'/out/route1/'+path.relative_to(root).as_posix()
                        sftp.put(str(path),target+'.part')
                        sftp.posix_rename(target+'.part',target)
            print('Restored verified archived route1 images / receipts / packets',len(ordered))
            return
        program=HERE/(a.mode+'.py')
        version=hashlib.sha256(program.read_bytes()).hexdigest()[:16]
        runner=program.stem+'-'+version+'.py'
        files=[HERE/p for p in a.extra]+[p for p in (HERE/'input').rglob('*') if p.is_file()]
        if len(files)<3:raise RuntimeError('Missing unified inputs')
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            z.write(program,runner)
            for f in files:z.write(f,f.relative_to(HERE).as_posix())
            for f in (HERE.parents[1]/'style_condition').glob('*.py'):z.write(f,'style_condition/'+f.name)
            z.write(HERE.parents[1]/'runtime.json','runtime.json')
            z.write(HERE/'gpu_queue.py','gpu_queue.py')
            z.write(HERE/'archive_outputs.py','archive_outputs.py')
            if a.mode in ('route3','route3_semantic'):z.write(HERE.parents[1]/'work/vaa-three-1125/strict/native_strict.py','native_strict.py')
        data=buf.getvalue()
        bundle=a.mode+'-bundle.zip'
        with paramiko.SFTPClient.from_transport(tr,window_size=8*2**20) as s:
            s.putfo(io.BytesIO(data),ROOT+'/'+bundle+'.part')
            if link.execute(tr,cd+'sha256sum '+bundle+'.part').split()[0]!=hashlib.sha256(data).hexdigest():raise ValueError('upload mismatch')
            s.posix_rename(ROOT+'/'+bundle+'.part',ROOT+'/'+bundle)
        link.execute(tr,cd+PY+' -m zipfile -e '+bundle+' .')
        defaults=['--input','input','--out','out/route1','--model','/root/cloud-storage/vaa-r5/models/Qwen-Image','--upstream','/root/cloud-storage/vaa-r5/src/upstream','--vaa','/root/cloud-storage/omni22-cfg-trial-20261120/runtime'] if a.mode=='route1' else []
        queue=PY+' -u gpu_queue.py --managed -- '
        job=a.mode+'-'+hashlib.sha256(json.dumps([version,a.args]).encode()).hexdigest()[:12]
        cmd='export PYTHONPATH="$PWD:/root/cloud-storage/week-20261124/endpoint-round-a-24041aa3/code:$PYTHONPATH" VAA_CODE_ROOT="$PWD"; '+queue+PY+' -u '+runner+' '+' '.join(map(quote,defaults+a.args))+' 2>&1 | tee '+job+'.log'
        if not a.fetch_only:
            link.stream_command(tr,cd+'HF_HUB_DISABLE_PROGRESS_BARS=1 bash -o pipefail -c '+quote(cmd))
        output=a.args[a.args.index('--out')+1] if '--out' in a.args else 'out/'+a.mode
        archive=job+'-results.zip'
        link.execute(tr,cd+PY+' archive_outputs.py '+quote(output)+' '+quote(archive))
        with paramiko.SFTPClient.from_transport(tr,window_size=16*2**20) as s:
            local=HERE/(archive+'.part');s.get(ROOT+'/'+archive,str(local))
            if link.digest(local)!=link.execute(tr,cd+'sha256sum '+archive).split()[0]:raise ValueError('download mismatch')
        out=HERE/'out';out.mkdir(exist_ok=True)
        with zipfile.ZipFile(local) as z:
            for entry in z.infolist():
                target=(out/entry.filename).resolve()
                if not target.is_relative_to(out.resolve()): raise ValueError('archive member escaped output')
            z.extractall(out)
        local.unlink();print('verified download',a.mode,flush=True)


if __name__=='__main__':main()
