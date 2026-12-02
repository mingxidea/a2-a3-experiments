"""Fetch completed A2 source batches from the experiment host, with pinned server identity."""
import csv
import getpass
import hashlib
import json
from pathlib import Path
import shutil
import socket
import tarfile
import time

import paramiko

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/A2"
PILOT = ROOT / "results/kodak-dual-native-22"
REMOTE = "/root/cloud-storage/A2-kodak24/"
HOST = "gpu.example.invalid"
SOURCES = [f"kodim{i:02d}" for i in range(1, 25)]
REUSED = {"kodim03", "kodim13", "kodim23"}


def fetch(sftp, name):
    path = OUT / name
    temp = path.with_suffix(".download")
    sftp.get(REMOTE + name, str(temp))
    temp.replace(path)
    if path.suffix == ".tar":
        with tarfile.open(path) as archive:
            for member in archive:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(member.name)
            archive.extractall(OUT, filter="data")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    password = getpass.getpass("Experiment SSH password: ")
    for source in REUSED:
        shutil.copytree(PILOT / "outputs" / source, OUT / "outputs" / source, dirs_exist_ok=True)
    shutil.copytree(PILOT / "warm-output", OUT / "warm-output", dirs_exist_ok=True)
    shutil.copyfile(PILOT / "warm.exit", OUT / "warm.exit")
    for method in ["fr", "csd", "liqe", "qualiclip", "qrealign"]:
        if not (OUT / f"{method}.json").exists():
            shutil.copyfile(PILOT / f"{method}.json", OUT / f"{method}.json")
    required = set(SOURCES) - REUSED
    done = set()
    failures = 0
    while True:
        try:
            with socket.create_connection((HOST, 63755), timeout=30) as sock, paramiko.Transport(sock) as tr:
                tr.get_security_options().key_types = ("ssh-ed25519",)
                tr.start_client(timeout=30)
                if hashlib.sha256(tr.get_remote_server_key().asbytes()).hexdigest() != "c3b93ccd450ce87452ee6904ca5292e9db995ab7417878a3934d38119d75e98c":
                    raise ValueError("Unexpected SSH server key")
                tr.auth_password("root", password)
                tr.set_keepalive(30)
                with paramiko.SFTPClient.from_transport(tr) as sftp:
                    sftp.get_channel().settimeout(60)
                    for name in ["protocol.tar", "streams.tar"]:
                        if not (OUT / name).exists():
                            fetch(sftp, name)
                    while True:
                        names = set(sftp.listdir(REMOTE))
                        for source in sorted(required - done):
                            if source + ".tar" in names:
                                fetch(sftp, source + ".tar")
                                if len(list((OUT / "outputs" / source).glob("*.json"))) != 22:
                                    raise ValueError(source)
                                done.add(source)
                                print(source, "received,", (len(done)+3)*22, "/ 528", flush=True)
                        failures = 0
                        if done == required and "native.exit" in names:
                            fetch(sftp, "native.exit")
                            fetch(sftp, "native.log")
                            return
                        time.sleep(45)
        except (OSError, EOFError, paramiko.SSHException) as exc:
            failures += 1
            print(type(exc).__name__, str(exc), flush=True)
            if failures >= 5:
                raise
            time.sleep(15)


if __name__ == "__main__":
    main()
