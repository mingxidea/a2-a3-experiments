"""Retrieve only the images selected by the audit; verify every file against the A4 inventory."""
import argparse
import getpass
import hashlib
import json
from pathlib import Path
import paramiko

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--host',required=True)
parser.add_argument('--port',required=True,type=int)
parser.add_argument('--user',required=True)
parser.add_argument('--new-root',required=True)
parser.add_argument('--old-root',required=True)
parser.add_argument('--fingerprint',required=True,help='SHA-256 of binary SSH host key, hex')
args=parser.parse_args()
here=Path(__file__).resolve().parent
class Pin(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self,client,hostname,key):
        if hashlib.sha256(key.asbytes()).hexdigest()!=args.fingerprint:
            raise RuntimeError('Unexpected SSH host key')
client=paramiko.SSHClient()
client.set_missing_host_key_policy(Pin())
client.connect(args.host,port=args.port,username=args.user,password=getpass.getpass('SSH password: '),
               look_for_keys=False,allow_agent=False,timeout=20)
manifest=json.loads((here/'audit_asset_manifest.json').read_text('utf-8'))
with client, client.open_sftp() as sftp:
    for i,item in enumerate(manifest,1):
        dest=here/'public'/item['path']
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest()==item['sha256']:
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        if item['unified'].startswith('references/'):
            remote=args.new_root+'/results/reference/'+item['unified'].split('/')[-1]
        elif item['asset_set']=='new':
            remote=args.new_root+'/'+item['archive']
        else:
            remote=args.old_root+'/'+item['archive'].split('results/A3/kodak24-new10/assets/',1)[1]
        tmp=dest.with_suffix('.part')
        sftp.get(remote,str(tmp))
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Digest mismatch for '+item['unified'])
        tmp.replace(dest)
        if i%20==0:
            print(f'{i}/{len(manifest)}',flush=True)
print('Verified',len(manifest),'selected image files')