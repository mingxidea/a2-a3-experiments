"""Cache SHA-verified A4 train/dev PNGs as lossless canonical 256px RGB pixels."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

from PIL import Image, ImageOps, __version__ as PILLOW_VERSION

from restore_assets import MANIFEST_SHA, load_assets


SIZE = (256, 256)
MAGIC = b"A4RGB1\0"
PIXEL_BYTES = SIZE[0] * SIZE[1] * 3
PREPROCESS = {"exif_transpose": True, "mode": "RGB", "size": list(SIZE),
              "resample": "BICUBIC", "pillow": PILLOW_VERSION}
# SHA of canonical {relative PNG path: original SHA-256} for both roles and both splits.
PINNED_PATHS_SHA = "cc98d27bf84dd6ea7c611423668cfebabe0d6b4cd8cca9f3e301edd1722746a6"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def object_root(directory):
    profile = hashlib.sha256(canonical(PREPROCESS)).hexdigest()
    return directory / "objects" / profile


def object_path(root, source_sha):
    return root / source_sha[:2] / (source_sha + ".rgb")


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as handle:
        partial = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            handle.close()
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)


def read_object(path, source_sha, pixel_sha=None):
    data = path.read_bytes()
    prefix = MAGIC + bytes.fromhex(source_sha)
    start = len(prefix) + 32
    if len(data) != start + PIXEL_BYTES or not data.startswith(prefix):
        raise ValueError(f"Invalid RGB size, format or source hash: {path}")
    pixels = data[start:]
    digest = hashlib.sha256(pixels).digest()
    if digest != data[len(prefix):start] or (pixel_sha is not None and digest.hex() != pixel_sha):
        raise ValueError(f"RGB pixel hash mismatch: {path}")
    return digest.hex(), pixels


def cache_source(root, cache, sha, asset):
    size, _, aliases = asset
    original = None
    verified_files = set()
    for alias in dict.fromkeys(aliases):
        with (root / alias).open("rb") as handle:
            stat = os.fstat(handle.fileno())
            if stat.st_size != size:
                raise ValueError(f"Original PNG byte count mismatch: {alias}")
            identity = (stat.st_dev, stat.st_ino)
            if identity in verified_files:
                continue
            payload = handle.read()
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError(f"Original PNG SHA-256 mismatch: {alias}")
        verified_files.add(identity)
        if original is None:
            original = payload

    path = object_path(cache, sha)
    try:
        pixel_sha, _ = read_object(path, sha)
    except (FileNotFoundError, ValueError):
        with Image.open(io.BytesIO(original)) as source:
            if source.format != "PNG":
                raise ValueError(f"Expected PNG for {aliases[0]}")
            pixels = ImageOps.exif_transpose(source).convert("RGB").resize(SIZE, Image.Resampling.BICUBIC).tobytes()
        digest = hashlib.sha256(pixels).digest()
        atomic_write(path, MAGIC + bytes.fromhex(sha) + digest + pixels)
        pixel_sha, saved = read_object(path, sha, digest.hex())
        if saved != pixels:
            raise ValueError(f"Cached pixels differ from decoded source: {aliases[0]}")
        return sha, pixel_sha, False
    return sha, pixel_sha, True


def build_cache(assets, root, output, workers):
    if workers < 1:
        raise ValueError("Expected at least one cache worker")
    paths = {str(alias): sha for sha, (_, _, aliases) in assets.items() for alias in aliases}
    if hashlib.sha256(canonical(paths)).hexdigest() != PINNED_PATHS_SHA:
        raise ValueError("The source path/SHA mapping differs from the pinned train/dev manifest")
    cache = object_root(output)
    pixels, reused, errors = {}, 0, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(cache_source, root, cache, sha, row): sha for sha, row in assets.items()}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                sha, pixels_sha, hit = job.result()
                pixels[sha] = pixels_sha
                reused += hit
            except (OSError, ValueError) as error:
                errors.append(f"{jobs[job]}: {error}")
            if i % 250 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} RGB objects, {reused} reused, {len(errors)} errors", flush=True)
    if errors:
        details = "\n".join(errors[:10])
        raise RuntimeError(f"Could not prepare {len(errors)} RGB objects; verified objects can be reused.\n{details}")
    index = dict(schema=1, manifest_sha256=MANIFEST_SHA, preprocess=PREPROCESS, paths=paths, pixels_sha256=pixels)
    atomic_write(output / "index.json", canonical(index) + b"\n")
    return {"paths": len(paths), "unique_objects": len(pixels), "reused": reused, "built": len(pixels) - reused}


class FrozenRGB:
    """Read canonical images by original path. No persistent file or process handles."""

    def __init__(self, cache_path, asset_root):
        directory = Path(cache_path)
        index = json.loads((directory / "index.json").read_bytes())
        self.paths = index["paths"]
        self.pixels = index["pixels_sha256"]
        if (index.get("schema") != 1 or index.get("manifest_sha256") != MANIFEST_SHA
                or index.get("preprocess") != PREPROCESS
                or hashlib.sha256(canonical(self.paths)).hexdigest() != PINNED_PATHS_SHA
                or set(self.paths.values()) != self.pixels.keys()):
            raise ValueError(f"Incompatible RGB index, rebuild with rgb_cache.py: {directory}")
        self.root = Path(os.path.abspath(asset_root))
        self.cache = object_root(directory.absolute())

    def image(self, absolute_source_path):
        relative = Path(os.path.abspath(absolute_source_path)).relative_to(self.root).as_posix()
        sha = self.paths[relative]
        _, pixels = read_object(object_path(self.cache, sha), sha, self.pixels[sha])
        return Image.frombytes("RGB", SIZE, pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory to pass to train_style_r03.py --rgb-cache")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(build_cache(load_assets(args.manifest), args.asset_root, args.output, args.workers)), flush=True)


if __name__ == "__main__":
    main()
