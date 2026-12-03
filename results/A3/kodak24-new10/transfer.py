"""Collect verified source/rate bundles over SSH, resuming from complete local receipts."""
import argparse
from collections import defaultdict
import getpass
import hashlib
import io
import json
from pathlib import Path
import shlex
import struct
import tarfile
import time

import paramiko


STYLES = {"Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli"}
SOURCES = {f"kodim{i:02}" for i in range(1, 25)}
PHASES = {"stage-1a": ("R020", "R055", "R120"), "stage-1b": ("R160",)}
LIMITS = {"R020": 983, "R055": 2703, "R120": 5898, "R160": 7864}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(data)
    temp.replace(path)


def command(client, remote, script):
    _, out, err = client.exec_command("cd " + shlex.quote(remote) + " && " + script)
    data = out.read()
    if out.channel.recv_exit_status():
        raise RuntimeError(err.read().decode(errors="replace")[-1500:])
    return data


def artifacts(phase, key, rows):
    files = {f"fit/{key}/{name}" for name in ("content.bin", "reference.npy", "training.json")}
    for r in rows:
        assert r["key"] == key and r["style"] in STYLES
        for col, folder, suffix in (("image", "out", ".png"), ("receipt", "out", ".json"),
                                    ("stream", "streams", ".installed.bin")):
            expected = f"{phase}/{folder}/{key}/{r['style']}{suffix}"
            assert r[col] == expected
            files.add(expected)
        files.add(r["stream"].replace(".installed.bin", ".first-use.bin"))
    return files


def verify(local, phase, row):
    r = dict(row)
    img = (local / r["image"]).read_bytes()
    receipt = (local / r["receipt"]).read_bytes()
    generation = json.loads(receipt)
    warm = (local / r["stream"]).read_bytes()
    cold = (local / r["stream"].replace(".installed.bin", ".first-use.bin")).read_bytes()
    frame = (local / "fit" / r["key"] / "content.bin").read_bytes()
    source, tag = r["source"], r["tag"]
    assert source in SOURCES and tag in PHASES[phase] and r["key"] == f"{source}-{tag}"
    assert (r["width"],r["height"]) in ((768,512),(512,768))
    assert r["reused"] == (source in {"kodim03","kodim13","kodim23"} and tag == "R020")
    assert generation["output_size"] == [r["width"], r["height"]]
    assert generation["style_id"] == r["style"] and generation["source_id"] == r["key"]
    assert generation["output_sha256"] == digest(img) and r["stream_sha256"] == digest(warm)
    assert (generation["sigma"], generation["cfg"], generation["seed"], generation["denoise_steps"],
            generation["content_gain"], generation["style_gain"], generation["native_cfg"]) == (1,4,42,30,1,1,True)
    assert frame[:4] == b"A3R3" and digest(frame[:-32]) == frame[-32:].hex()
    assert digest(frame) == r["content_frame_sha256"]
    assert warm[:-6] == struct.pack(">BI", 1, len(frame)) + frame and warm[-6:-1] == struct.pack(">BI",3,1)
    assert cold.startswith(warm[:-6]) and cold.endswith(warm[-6:])
    bank = cold[len(warm)-6:-6]
    assert bank[:5] == struct.pack(">BI",2,len(bank)-5)
    assert digest(bank[5:]) == r["style_sha256"] == generation["style_sha256"]
    assert r["packet_format"] == "A3R3" and r["receiver_exact"] and r["max_abs_error"] == 0
    assert len(warm) == r["installed_bytes"] <= LIMITS[tag]
    assert len(warm)*8/393216 == r["bpp"] == r["installed_bpp"]
    assert len(cold)*8/393216 == r["first_use_bpp"]
    return dict(r, image_sha256=digest(img), receipt_sha256=digest(receipt))


def sync(client, remote, local):
    listing = set(command(client, remote, "find . -type f -printf '%P\\n'").decode().splitlines())
    final = 0
    for phase, tags in PHASES.items():
        plan = phase + "/prepared.json"
        if plan not in listing:
            continue
        if not (local/plan).is_file():
            write(local/plan, command(client, remote, "cat " + plan))
        groups = defaultdict(list)
        for r in json.loads((local/plan).read_bytes()):
            groups[r["key"]].append(r)
        assert set(groups) == {f"{s}-{t}" for s in SOURCES for t in tags}
        collected = []
        for key, rows in groups.items():
            assert len(rows) == 10 and {r["style"] for r in rows} == STYLES
            checkpoint = local / phase / "verified" / (key + ".json")
            if checkpoint.is_file():
                collected.extend(json.loads(checkpoint.read_bytes()))
                continue
            files = artifacts(phase, key, rows)
            if not files <= listing:
                continue
            archive = command(client, remote, "tar -cf - -- " + " ".join(map(shlex.quote, sorted(files))))
            with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
                assert set(bundle.getnames()) == files and len(bundle.getnames()) == len(files)
                for member in bundle:
                    assert member.isfile()
                    write(local/member.name, bundle.extractfile(member).read())
            verified = [verify(local, phase, r) for r in rows]
            write(checkpoint, json.dumps(verified, indent=2).encode())
            collected.extend(verified)
            print(phase, key, "verified", flush=True)
        write(local/phase/"rows.json", json.dumps(collected, indent=2).encode())
        if len(collected) == len(groups)*10 and phase+"/rows.json" in listing:
            remote_rows = json.loads(command(client, remote, "cat "+phase+"/rows.json"))
            if len(remote_rows) == len(collected):
                by_key = lambda rs: {(r["key"],r["style"]):r for r in rs}
                assert by_key(remote_rows) == by_key(collected)
                final += len(collected)
    if "run.exit" in listing:
        code = command(client, remote, "cat run.exit").strip()
        if code != b"0":
            raise RuntimeError("Cloud renderer exited " + code.decode())
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--user", default="root")
    p.add_argument("--host-sha256", required=True)
    p.add_argument("--remote", required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    class PinnedKey(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self, client, hostname, key):
            if digest(key.asbytes()) != args.host_sha256:
                raise ValueError("Unexpected SSH host key")
    password = getpass.getpass("SSH password: ")
    while True:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(PinnedKey())
        try:
            client.connect(args.host,port=args.port,username=args.user,password=password,timeout=30,
                           look_for_keys=False, allow_agent=False)
            client.get_transport().set_keepalive(20)
            while True:
                count = sync(client,args.remote,args.data)
                if count == 960 or not args.watch:
                    return
                time.sleep(55)
        except (EOFError, OSError, paramiko.SSHException) as ex:
            if not args.watch or isinstance(ex, paramiko.AuthenticationException):
                raise
            print(type(ex).__name__, "will reconnect", flush=True)
            time.sleep(30)
        finally:
            client.close()


if __name__ == "__main__":
    main()
