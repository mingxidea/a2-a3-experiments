"""Pinned DiffusionDB shard downloads, checksums, and a content-addressed manifest."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import zipfile
import requests
from PIL import Image, ImageOps

DATA_REVISION = "fb620fbe49fa4420e0734bd9c0df11f51176b61f"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
MODEL_ID = "openai/clip-vit-base-patch32"
SHARD1_SHA = "a20b2b7f760c204f228d0f0ebd92ca0caf37e56e03f706f5a4dd2a3d4a30c55b"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def download(url, path, sha=None, expected_size=None):
    path = Path(path)
    if path.is_file() and (sha is None or digest(path) == sha):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    if expected_size is not None:
        # Preserve a truncated prior transfer and resume bounded HTTP ranges.
        if path.is_file() and path.stat().st_size < expected_size and not tmp.exists():
            path.replace(tmp)
        elif path.is_file():
            path.replace(path.with_suffix(path.suffix + ".invalid"))
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset > expected_size:
            raise ValueError("Partial download exceeds pinned file size")
        while offset < expected_size:
            end = min(offset + 32*1024*1024, expected_size)-1
            with requests.get(url+f"?download=true&offset={offset}",headers={"Range":f"bytes={offset}-{end}"},stream=True,timeout=(25,90)) as r:
                r.raise_for_status()
                if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Server did not honor byte range; refusing ambiguous resume")
                received = 0
                with tmp.open("ab") as f:
                    for block in r.iter_content(1024*1024):
                        if received + len(block) > end-offset+1:raise ValueError("Range response too large")
                        f.write(block);received += len(block)
                if received != end-offset+1:raise ValueError("Incomplete range response; partial file retained")
                offset += received
            print(f"Downloaded {path.name}: {offset}/{expected_size}",flush=True)
        if tmp.stat().st_size != expected_size or (sha and digest(tmp) != sha):
            raise ValueError(f"Pinned size/SHA256 mismatch: {path.name}")
        tmp.replace(path)
        return
    print(f"Downloading {path.name}", flush=True)
    # Finite request timeouts and an overall deadline avoid unbounded stalled runs.
    started = time.monotonic()
    with requests.get(url + "?download=true", stream=True, timeout=(25, 90)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for block in r.iter_content(1024 * 1024):
                if time.monotonic() - started > 1800:
                    raise TimeoutError(f"Download deadline exceeded: {path.name}")
                f.write(block)
        length = r.headers.get("Content-Length")
        if length is not None and tmp.stat().st_size != int(length):
            raise ValueError(f"Incomplete transfer: {path.name}")
    if sha and digest(tmp) != sha:
        raise ValueError(f"SHA256 mismatch for {path.name}")
    tmp.replace(path)


def prepare_model(root):
    path = Path(root) / "clip-vit-base-patch32"
    api = requests.get(f"https://huggingface.co/api/models/{MODEL_ID}/revision/{MODEL_REVISION}?blobs=true", timeout=30)
    api.raise_for_status()
    files = {s["rfilename"]: s for s in api.json()["siblings"]}
    names = ["config.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json",
             "vocab.json", "merges.txt", "tokenizer.json", "pytorch_model.bin"]
    for name in names:
        sha = files[name].get("lfs", {}).get("sha256")
        download(f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}", path / name, sha)
    write_json(path / "provenance.json", {"id": MODEL_ID, "revision": MODEL_REVISION,
               "sha256": {n: digest(path / n) for n in names}})
    return path


def prepare_dataset(root, shards):
    root = Path(root).resolve()
    if (root/"manifest.jsonl").exists():
        raise FileExistsError("Dataset manifest already exists; choose a new versioned data directory")
    if not shards or any(not 1<=n<=2000 for n in shards):raise ValueError("Expected shard numbers 1..2000")
    # Pin and verify EVERY archive, not only shard 1. Follow pagination if needed.
    needed={f"images/part-{n:06d}.zip" for n in shards}; remote={}
    api=f"https://huggingface.co/api/datasets/poloclub/diffusiondb/tree/{DATA_REVISION}/images?limit={min(max(shards),1000)}"
    while api and needed-set(remote):
        response=requests.get(api,timeout=40);response.raise_for_status()
        remote.update({item["path"]:item for item in response.json() if item["path"] in needed})
        api=response.links.get("next",{}).get("url")
    if needed-set(remote):raise ValueError("Requested archive metadata not found")
    write_json(root/"download-provenance.json",{"revision":DATA_REVISION,"files":remote})
    for number in shards:
        if not 1 <= number <= 2000:
            raise ValueError("DiffusionDB 2M shard must be between 1 and 2000")
        name = f"part-{number:06d}"
        archive = root / "archives" / (name + ".zip")
        url = f"https://huggingface.co/datasets/poloclub/diffusiondb/resolve/{DATA_REVISION}/images/{name}.zip"
        info=remote[f"images/{name}.zip"]
        download(url, archive, info["lfs"]["oid"],info["size"])
        target = root / "images" / name
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                dest = (target / member.filename).resolve()
                if not dest.is_relative_to(target.resolve()):
                    raise ValueError("Unsafe ZIP path")
                if not dest.is_file() or dest.stat().st_size != member.file_size:
                    z.extract(member, target)
    rows, seen = [], set()
    for number in shards:
        target = root / "images" / f"part-{number:06d}"
        metadata = {}
        for f in target.rglob("*.json"):
            metadata.update(json.loads(f.read_text(encoding="utf-8")))
        for p in sorted(target.rglob("*.png")):
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                pixel_hash = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                width, height = im.size
            if pixel_hash in seen:
                continue
            seen.add(pixel_hash)
            prompt = metadata.get(p.name, {}).get("p", "")
            group = hashlib.sha256(" ".join(prompt.lower().split()).encode()).hexdigest() if prompt else pixel_hash
            bucket = int(group[:8], 16) % 100
            rows.append({"image_id": p.stem, "path": p.relative_to(root).as_posix(),
                         "sha256": digest(p), "pixel_sha256": pixel_hash, "width": width, "height": height,
                         "prompt": prompt, "group_id": group,
                         "split": "train" if bucket < 80 else "validation" if bucket < 90 else "test"})
    if not rows:
        raise ValueError("No images found in the requested shards")
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(root / "dataset.json", {"id": "poloclub/diffusiondb", "revision": DATA_REVISION,
               "shards": shards, "images": len(rows), "deduplication": "decoded RGB pixel SHA256",
               "split": "normalized original prompt groups, deterministic 80/10/10 hash buckets",
               "license": "CC0-1.0 (dataset card); assess underlying image rights for redistribution",
               "archives_sha256": {f"part-{n:06d}": digest(root / "archives" / f"part-{n:06d}.zip") for n in shards}})
    return rows


def read_manifest(root):
    root = Path(root).resolve()
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Empty manifest or duplicate image IDs")
    for r in rows:
        path = (root / r["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != r["sha256"]:
            raise ValueError(f"Missing, unsafe, or changed image: {r['image_id']}")
    return rows
