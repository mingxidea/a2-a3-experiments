"""Run the nine frozen A2 delivery targets through the CompressAI entropy coder."""
import argparse
import csv
import getpass
import hashlib
import json
from pathlib import Path
import shlex
import tarfile

import paramiko
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REMOTE = "/root/cloud-storage/a2-style-compressai-demo"
CASES = [(source, style) for source in ("kodim03", "kodim13", "kodim23")
         for style in ("Line", "Pop_Art", "Pixel")]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(client, command):
    _, stdout, stderr = client.exec_command(command)
    for line in stdout:
        print(line.rstrip(), flush=True)
    error = stderr.read().decode(errors="replace")
    if stdout.channel.recv_exit_status():
        raise RuntimeError(error[-3000:])


def target(source, style):
    return ROOT / "results/A2/outputs" / source / f"{style}.png"


def run(host, port):
    command = """TORCH_HOME="$PWD/model-cache" denv/bin/python -u cpu_worker.py"""
    with paramiko.SSHClient() as client:
        client.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
        client.connect(host, port, "root", password=getpass.getpass("SSH password: "),
                       timeout=20, allow_agent=False, look_for_keys=False)
        execute(client, f"mkdir -p {REMOTE}/targets")
        with client.open_sftp() as sftp:
            sftp.put(str(HERE / "cpu_worker.py"), REMOTE+"/cpu_worker.py")
            checks = []
            for source, style in CASES:
                path = target(source, style)
                name = f"targets/{source}--{style}.png"
                sftp.put(str(path), REMOTE+"/"+name)
                checks.append(sha(path)+"  "+name)
            payload = "\n".join(checks)+"\n"
            execute(client, f"cd {REMOTE} && printf '%s' {shlex.quote(payload)} | sha256sum -c -")
        execute(client, f"cd {REMOTE} && {command} && tar -cf returned-cpu.tar decoded-cpu")
        with client.open_sftp() as sftp:
            sftp.get(REMOTE+"/returned-cpu.tar", str(HERE/"returned-cpu.tar"))
    collect()


def collect():
    archive = HERE / "returned-cpu.tar"
    with tarfile.open(archive) as bundle:
        for member in bundle:
            dest = HERE / member.name
            if not dest.resolve().is_relative_to((HERE/"decoded-cpu").resolve()):
                raise ValueError(member.name)
            if member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(bundle.extractfile(member).read())
    rows = []
    for source, style in CASES:
        with Image.open(target(source, style)) as original:
            width, height = original.size
        for quality in range(1, 9):
            stream = HERE / "decoded-cpu" / f"{source}--{style}" / f"hyperprior-{quality}.bin"
            image = stream.with_suffix(".png")
            receipt = json.loads(stream.with_suffix(".json").read_bytes())
            size = stream.stat().st_size
            bpp = 8 * size / (width * height)
            with Image.open(image) as frame:
                assert frame.size == (width, height)
                frame.verify()
            assert (receipt["sha256"],receipt["bytes"],receipt["bpp"]) == (sha(stream), size, bpp)
            rows.append(dict(source=source,style=style,setting=quality,bpp=bpp,bytes=size,
                             stream=stream.relative_to(ROOT).as_posix(),image=image.relative_to(ROOT).as_posix(),
                             target_sha256=sha(target(source, style)),stream_sha256=sha(stream),image_sha256=sha(image)))
    with (HERE/"scores.new").open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (HERE/"scores.new").replace(HERE/"scores.csv")
    archive.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "collect"])
    parser.add_argument("--host", default="gpu.example.invalid")
    parser.add_argument("--port", type=int, default=61049)
    args = parser.parse_args()
    if args.mode == "collect":
        collect()
    else:
        run(args.host, args.port)
