"""Run the frozen ablation trainer on verified 384px pixels with its original augmentation."""
import argparse
import os
from pathlib import Path
import sys

import phase13_cache384 as cache
import train_style_ablation as base


class CachedImages(base.Images):
    def __init__(self, rows, args, training=False, epoch=0):
        super().__init__(rows, args, training, epoch)
        self.cache_path = args.cache384

    def read(self, relative, transform):
        if self.cache_pid != os.getpid():
            self.cache = cache.Frozen384(self.cache_path, self.root)
            self.cache_pid = os.getpid()
        # image_in_frame at equal size copies the pixels and implements exactly
        # the frozen trainer's rounding of its 256-coordinate crop on 384 inputs.
        return base.image_in_frame(self.cache.image(self.root / relative), (384,384), "square", transform)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--rgb384-cache", required=True, type=Path)
    extra, rest = p.parse_known_args()
    args = base.arguments(rest)
    if (args.size, args.resize_mode, args.rgb_cache) != (384, "square", None):
        p.error("384 cache requires --size 384 --resize-mode square and no --rgb-cache")
    args.cache384 = extra.rgb384_cache.resolve(strict=True)
    cache.Frozen384(args.cache384, args.asset_root)
    engine = base.runtime(args)
    engine.Images = CachedImages
    original_protocol = engine.protocol
    def protocol(options):
        result = original_protocol(options)
        for source in (Path(__file__), Path(cache.__file__), Path(cache.rgb_cache.__file__)):
            result["source_sha256"][source.name] = cache.digest(source)
        result["rgb384_cache"] = dict(verified_chw_sha256=cache.GOLDEN,
                                     index_sha256=cache.digest(options.cache384 / "index.json"))
        return result
    engine.protocol = protocol
    engine.main()


if __name__ == "__main__":
    main()
