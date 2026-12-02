"""Receive completed fixed-grid groups from the remote experiment using an SSH client."""
import hashlib
import io
import json
import shlex
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STYLES = ("Pixel", "3D_Chibi", "Pop_Art", "Paper_Cutting")


def receive(client, remote):
    def command(cmd):
        _, stdout, stderr = client.exec_command("cd " + shlex.quote(remote) + " && " + cmd)
        data = stdout.read()
        if stdout.channel.recv_exit_status():
            raise RuntimeError(stderr.read().decode(errors="replace"))
        return data

    listing = set(command("find fit render -type f 2>/dev/null; true").decode().splitlines())
    files = []
    for source in ("kodim03", "kodim13", "kodim23"):
        for tag in ("R020", "R035", "R055", "R080", "R120", "R160", "R220"):
            key = f"{source}-{tag}"
            fit = f"fit/{key}"
            if f"{fit}/training.json" in listing:
                files.extend(f"{fit}/{name}" for name in ("content.bin", "reference.npy", "training.json"))
            for style in STYLES:
                stem = f"render/out/{key}/{style}"
                if stem + ".json" in listing and stem + ".png" in listing:
                    files.extend((stem + ".png", stem + ".json",
                                  f"render/streams/{key}/{style}.installed.bin",
                                  f"render/streams/{key}/{style}.first-use.bin"))
    for manifest in ("render/prepared.json", "render/rows.json"):
        if manifest in listing:
            files.append(manifest)
    needed = {name for name in files if name in ("render/prepared.json", "render/rows.json")
              or not (HERE / name).is_file()}
    if needed:
        archive = command("tar -cf - -- " + " ".join(map(shlex.quote, sorted(needed))))
        with tarfile.open(fileobj=io.BytesIO(archive)) as contents:
            for member in contents:
                if not member.isfile() or member.name not in needed:
                    raise ValueError(member.name)
                target = HERE / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + ".part")
                temporary.write_bytes(contents.extractfile(member).read())
                temporary.replace(target)
                needed.remove(member.name)
        if needed:
            raise ValueError(f"Missing archive members: {needed}")
    prepared = HERE / "render/prepared.json"
    checked = []
    if prepared.exists():
        for row in json.loads(prepared.read_bytes()):
            image = HERE / row["image"]
            receipt = image.with_suffix(".json")
            if not receipt.is_file():
                continue
            meta = json.loads(receipt.read_bytes())
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            packet = (HERE / row["stream"]).read_bytes()
            if not (meta["output_sha256"] == digest and meta["source_id"] == row["key"] and
                    meta["style_id"] == row["style"] and hashlib.sha256(packet).hexdigest() == row["stream_sha256"]):
                raise ValueError(row["key"])
            checked.append(dict(row, image_sha256=digest))
        temp = prepared.with_name("received.tmp")
        temp.write_text(json.dumps(checked, indent=2))
        temp.replace(prepared.with_name("received.json"))
    return len(list((HERE / "fit").glob("*/training.json"))), len(checked)
