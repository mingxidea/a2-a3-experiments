"""Return complete receiver outputs, validate each receipt, and update local row inventories."""
import hashlib
import io
import json
import shlex
import tarfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
PHASES = ("main", "header-ablation/r020", "header-ablation/a3r2/r020")


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".incoming")
    temp.write_bytes(data)
    temp.replace(path)


def sync(client, remote):
    def command(script):
        _, out, err = client.exec_command("cd " + shlex.quote(remote) + " && " + script)
        data = out.read()
        if out.channel.recv_exit_status():
            raise RuntimeError(err.read().decode(errors="replace"))
        return data

    listing = set(command("find main header-ablation -type f 2>/dev/null; true").decode().splitlines())
    requested = set()
    prepared = {}
    for phase in PHASES:
        name = phase + "/prepared.json"
        if name not in listing:
            continue
        p = HERE / name
        if not p.is_file():
            atomic(p, command("cat " + shlex.quote(name)))
        prepared[phase] = json.loads(p.read_bytes())
        for row in prepared[phase]:
            if row["receipt"] in listing:
                requested.update([row["image"], row["receipt"], row["stream"],
                                  row["stream"].replace(".installed.bin", ".first-use.bin")])
    requested.update(n for n in listing if n.startswith("header-ablation/same-content")
                     or ("/fit/" in n and n.rsplit("/", 1)[-1] in {"training.json", "content.bin", "reference.npy"}))
    missing = sorted(n for n in requested if n in listing and not (HERE / n).is_file())
    for pos in range(0, len(missing), 140):
        batch = set(missing[pos:pos+140])
        for name in batch:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or path.parts[0] not in ("main", "header-ablation"):
                raise ValueError(name)
        data = command("tar -cf - -- " + " ".join(shlex.quote(n) for n in sorted(batch)))
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            for member in archive:
                if member.name not in batch or not member.isfile():
                    raise ValueError(member.name)
                atomic(HERE / member.name, archive.extractfile(member).read())
                batch.remove(member.name)
        if batch:
            raise ValueError(batch)
    counts = {}
    for phase, records in prepared.items():
        rows = []
        for row in records:
            path = HERE / row["receipt"]
            if not path.is_file():
                continue
            meta = json.loads(path.read_bytes())
            image = (HERE / row["image"]).read_bytes()
            warm = (HERE / row["stream"]).read_bytes()
            cold = (HERE / row["stream"].replace(".installed.bin", ".first-use.bin")).stat().st_size
            digest = hashlib.sha256(image).hexdigest()
            pixels = row["width"] * row["height"]
            assert row["max_abs_error"] == 0 and row["bpp"] == len(warm)*8/pixels
            assert row["first_use_bpp"] == cold*8/pixels
            assert hashlib.sha256(warm).hexdigest() == row["stream_sha256"] and digest == meta["output_sha256"]
            assert meta["source_id"] == row["key"] and meta["style_id"] == row["style"]
            rows.append(dict(row, image_sha256=digest, receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        atomic(HERE / phase / "rows.json", json.dumps(rows, indent=2).encode())
        counts[phase] = len(rows)
    return counts
