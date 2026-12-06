"""Independently reinitialize only the narrow readout for the capacity experiment."""
import argparse
import os
from pathlib import Path
import sys

import torch
from torch import nn

import phase13_cache384 as cache
from phase13_cached_train import CachedImages
import train_style_ablation as base


def reset_readout(head, seed):
    # Instantiate on CPU, like C1 and C2, without altering the dropout RNG.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        for layer in head:
            if isinstance(layer, nn.Linear):
                other = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None)
                layer.load_state_dict(other.state_dict(), strict=True)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--rgb384-cache", type=Path)
    extra, rest = p.parse_known_args(sys.argv[1:])
    args = base.arguments(rest)
    if args.head != "narrow" or args.init_checkpoint is None:
        p.error("The reinitialization control requires a parent checkpoint and --head narrow")
    engine = base.runtime(args)
    source_files = [Path(__file__)]
    if extra.rgb384_cache:
        if args.rgb_cache or (args.size,args.resize_mode) != (384,"square"):
            p.error("A 384 RGB cache requires 384 square geometry and no 256 cache")
        args.cache384 = extra.rgb384_cache.resolve(strict=True)
        cache.Frozen384(args.cache384,args.asset_root)
        engine.Images = CachedImages
        import phase13_cached_train
        source_files += [Path(f.__file__) for f in (phase13_cached_train,cache,cache.rgb_cache)]
    original_protocol = engine.protocol
    def protocol(a):
        info = original_protocol(a)
        info["head_initialization"] = "fresh_narrow_from_paired_seed"
        for source in source_files:
            info["source_sha256"][source.name] = cache.digest(source)
        if extra.rgb384_cache:
            info["rgb384_cache"] = dict(verified_chw_sha256=cache.GOLDEN,
                                        index_sha256=cache.digest(a.cache384/"index.json"))
        return info
    def model(a):
        network, groups = base.build_model(a)
        reset_readout(groups["head"],a.seed)
        return network, groups
    engine.protocol, engine.initialize_model = protocol,model
    engine.main()


if __name__ == "__main__":
    main()
