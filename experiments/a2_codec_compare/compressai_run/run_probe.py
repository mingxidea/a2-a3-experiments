from pathlib import Path
import sys,getpass,json,paramiko
p=Path(__file__).resolve().parent
with paramiko.SSHClient() as c:
    c.load_system_host_keys(str(Path.home()/".ssh/known_hosts"))
    c.connect("gpu.example.invalid",61049,"root",password=getpass.getpass(),allow_agent=False,look_for_keys=False)
    w="/root/cloud-storage/a2-style-compressai-demo"
    with c.open_sftp() as s:s.put(str(p/'gpu_probe.py'),w+'/gpu_probe.py')
    _,o,e=c.exec_command(f"cd {w} && TORCH_HOME=$PWD/model-cache denv/bin/python gpu_probe.py")
    data=o.read()
    if o.channel.recv_exit_status():raise RuntimeError(e.read().decode()[-600:])
    out=json.loads(data); (p/'gpu-index-probe.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(out)
