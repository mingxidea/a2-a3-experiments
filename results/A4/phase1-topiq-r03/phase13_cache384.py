"""Build and verify the lossless 384px RGB cache against the original 3,438-image check."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import rgb_cache


GOLDEN = "048a1915418cc5e85cac40c9ea09702144670730d4345eea3bc1f657afe0cb0f"
proof_name = "phase13-cache384.json"
spec = importlib.util.spec_from_file_location("_phase13_rgb384", rgb_cache.__file__)
impl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(impl)
# Isolate mutable module constants from the unmodified 256px reader. Its
# existing file validation, atomic writer and per-read pixel hashes apply here.
impl.SIZE = (384, 384)
impl.PIXEL_BYTES = 384 * 384 * 3
impl.PREPROCESS = {**impl.PREPROCESS, "size": [384, 384]}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Frozen384(impl.FrozenRGB):
    def __init__(self, directory, asset_root):
        directory = Path(directory)
        receipt = json.loads((directory / proof_name).read_bytes())
        if (receipt["ordered_source_and_384_rgb_sha256"] != GOLDEN or receipt["unique_images"] != 3438
                or receipt["index_sha256"] != digest(directory / "index.json")):
            raise ValueError("384 RGB index differs from its verified source/pixel receipt")
        super().__init__(directory, asset_root)


def build(manifest, assets, output, workers):
    result = impl.build_cache(impl.load_assets(manifest), assets, output, workers)
    index_path = output / "index.json"
    index = json.loads(index_path.read_bytes())
    cache = impl.object_root(output)
    def tensor_sha(source):
        _, pixels = impl.read_object(impl.object_path(cache, source), source, index["pixels_sha256"][source])
        chw = np.frombuffer(pixels, dtype=np.uint8).reshape(384, 384, 3).transpose(2, 0, 1)
        return f"{source} {hashlib.sha256(chw.tobytes()).hexdigest()}\n".encode("ascii")

    aggregate = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(tensor_sha, sorted(index["pixels_sha256"])):
            aggregate.update(line)
    if len(index["pixels_sha256"]) != 3438 or aggregate.hexdigest() != GOLDEN:
        raise ValueError("384 tensor inventory differs from the archived original-PNG geometry audit")
    receipt = dict(unique_images=3438, ordered_source_and_384_rgb_sha256=GOLDEN,
                   index_sha256=digest(index_path), preprocess=index["preprocess"],
                   manifest_sha256=impl.MANIFEST_SHA)
    impl.atomic_write(output / proof_name, impl.canonical(receipt) + b"\n")
    print(json.dumps({**result, **receipt}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "asset-root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    build(args.manifest, args.asset_root, args.output, args.workers)
