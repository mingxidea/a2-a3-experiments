#!/usr/bin/env python
"""A6 CPU metric-scoring module: clip_i, CSD similarity, target-style rank.

Three archived metrics are reproduced with the *frozen* implementations, imported from a
mirror scoring root (see README.md / build_mirror.py):

  clip_i_cpu       dot product of the CLIP ViT-B/32 image embeddings of the generated
                   image and its reference -- exactly `style_condition.encoders.load_encoder
                   ("clip_b32", device)` + `float(a @ b)` as in results/A3/rd-k32768/score.py.
  csd_cpu          CSD cosine similarity against the reference -- frozen
                   `experiments.codec_demo.edition_style_eval.similarity_scorer()`.
  target_rank_cpu  1 + #{centres with similarity > similarity[target]} over the 22 frozen
                   style centres, via the frozen `target_result(embedding, style)`.

CPU only by construction: `CUDA_VISIBLE_DEVICES` is forced empty before torch is imported
and a non-CPU device is refused.  Threads are capped at 16 (default 2, the frozen setting).

Library use:
    import clip_csd_a6 as a6
    scorers = a6.load("cpu")
    rows = [{"id": "r1", "image": "out/a.png", "reference": "ref/a.png", "style": "Vector"}]
    a6.score_rows(scorers, rows, "/data/asset-root")

Batch CLI:
    python clip_csd_a6.py --input rows.csv --asset-root /data --output scores.csv --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

# Must happen before torch is imported anywhere in this process.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
MIRROR = Path(os.environ.get("CLIPCSD_ROOT", HERE / "root")).resolve()

# Requested A6 style order (fixed).  All ten are members of the frozen 22-style centre set.
STYLES = ["Vector", "Pop_Art", "LEGO", "Line", "Poly",
          "Origami", "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli"]
MAX_THREADS = 16


def _import_frozen():
    """Import the frozen modules from the mirror root (never from /root/repo)."""
    if str(MIRROR) not in sys.path:
        sys.path.insert(0, str(MIRROR))
    from style_condition.encoders import load_encoder
    from experiments.codec_demo.edition_style_eval import (STYLES as CENTER_STYLES,
                                                           similarity_scorer,
                                                           target_result)
    for module in (load_encoder.__module__, similarity_scorer.__module__):
        origin = Path(sys.modules[module].__file__).resolve()
        if MIRROR not in origin.parents:
            raise RuntimeError(f"frozen module resolved outside the mirror root: {origin}")
    return load_encoder, CENTER_STYLES, similarity_scorer, target_result


def _numpy2_pickle_compat():
    """Let the frozen `torch.load(..., weights_only=True)` open a numpy-1.x checkpoint.

    `preference_model/csd/model.py` allowlists `np.core.multiarray.scalar`.  On numpy>=2
    that attribute *is* `numpy._core.multiarray.scalar`, so torch registers the new path
    and the checkpoint's legacy `numpy.core.multiarray.scalar` GLOBAL stays blocked.
    torch's `(callable, "full.path")` form registers numpy's own scalar constructor under
    the legacy path the checkpoint stores, so no frozen code changes and no unsafe load.
    """
    import numpy as np
    import torch
    if int(np.__version__.split(".")[0]) < 2:
        return []
    scalar = getattr(getattr(np, "_core").multiarray, "scalar")
    legacy = "numpy.core.multiarray.scalar"
    registered = [path for item in torch.serialization.get_safe_globals()
                  if isinstance(item, tuple) for _, path in [item]]
    if legacy not in registered:
        torch.serialization.add_safe_globals([(scalar, legacy)])
    return [legacy]


def _transformers5_clip_compat():
    """Restore the transformers 4.x return contract of `CLIPModel.get_image_features`.

    transformers>=5 returns a `BaseModelOutputWithPooling` whose `pooler_output` holds
    `visual_projection(pooled_output)` -- exactly the tensor v4 returned directly.  The
    frozen encoder expects the tensor (`forward(images).float()`), so unwrap it.
    """
    from transformers import CLIPModel
    if getattr(CLIPModel.get_image_features, "_a6_v4_contract", False):
        return "already"
    original = CLIPModel.get_image_features

    def get_image_features(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if hasattr(out, "pooler_output"):
            return out.pooler_output
        if isinstance(out, tuple):
            return out[0]
        return out

    get_image_features._a6_v4_contract = True
    get_image_features.__wrapped__ = original
    CLIPModel.get_image_features = get_image_features
    return "unwrap-get_image_features"


def _transformers5_processor_compat():
    """Make `CLIPProcessor.from_pretrained` default to the slow (PIL) image processor.

    transformers>=5 loads `CLIPImageProcessorFast` by default ("breaking change ... may
    produce slightly different outputs").  The archived clip_i values were produced with
    the transformers-4 slow processor: on archived rows the slow path reproduces the CSV
    to <=5e-7 while the fast path is off by ~1.4e-4 (resize/antialias pixel delta 0.015).
    """
    from transformers import CLIPProcessor
    if getattr(CLIPProcessor.from_pretrained, "_a6_slow_processor", False):
        return "already"
    original = CLIPProcessor.from_pretrained

    def from_pretrained(*args, **kwargs):
        kwargs.setdefault("use_fast", False)
        return original(*args, **kwargs)

    from_pretrained._a6_slow_processor = True
    CLIPProcessor.from_pretrained = from_pretrained
    return "clip-processor-slow"


def load(device="cpu", threads=2):
    """Build and return the scorers once.  Returns a dict consumed by `score_rows`."""
    if str(device).lower() != "cpu":
        raise ValueError(f"a6 module is CPU only, refusing device={device!r}")
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible; export CUDA_VISIBLE_DEVICES='' before loading")
    shims = _numpy2_pickle_compat()
    clip_shim = _transformers5_clip_compat()
    processor_shim = _transformers5_processor_compat()
    load_encoder, center_styles, similarity_scorer, target_result = _import_frozen()
    # Frozen scorer: builds load_encoder('csd', device) and the 22x768 centre matrix from
    # root/results/codec-demo/centers.npz; it also calls torch.set_num_threads(2).
    csd_similarities = similarity_scorer(MIRROR)
    clip_encoder = load_encoder("clip_b32", "cpu")
    torch.set_num_threads(max(1, min(MAX_THREADS, int(threads))))
    return {
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "clip_encoder": clip_encoder,
        "csd_similarities": csd_similarities,
        "target_result": target_result,
        "center_styles": list(center_styles),
        "styles": list(STYLES),
        "mirror_root": str(MIRROR),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "numpy": __import__("numpy").__version__,
        "pickle_compat": shims,
        "clip_compat": clip_shim,
        "processor_compat": processor_shim,
    }


def _path(asset_root, rel):
    path = (Path(asset_root) / rel).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"missing asset {rel!r} under {asset_root}: {path}")
    return path


def _clip_i(scorer, image, reference):
    """Frozen call shape: encoder([generated, reference]) -> unit rows -> dot product."""
    from PIL import Image
    with Image.open(image) as im, Image.open(reference) as ref:
        a, b = scorer["clip_encoder"]([im, ref])
    return float(a @ b)


def _csd(scorer, image, style):
    """Frozen call shape: similarity_scorer([path]) -> target_result(similarity, style)."""
    similarity = scorer["csd_similarities"]([image])[0]
    csd, rank, _predicted = scorer["target_result"](similarity, style)
    return float(csd), int(rank)


def score_rows(scorers, rows, asset_root):
    """Score `rows` (image, reference, style) against `asset_root`.

    Rows may carry an optional `id` (echoed back).  Returns one dict per row with
    `id?`, `clip_i_cpu`, `csd_cpu`, `target_rank_cpu`.
    """
    known = set(scorers["center_styles"])
    out = []
    for index, row in enumerate(rows):
        style = row["style"]
        if style not in known:
            raise ValueError(f"row {index}: style {style!r} is not one of the frozen "
                             f"{len(scorers['center_styles'])} centres")
        image = _path(asset_root, row["image"])
        reference = _path(asset_root, row["reference"])
        clip_i = _clip_i(scorers, image, reference)
        csd, rank = _csd(scorers, image, style)
        record = {}
        if row.get("id") is not None and str(row["id"]) != "":
            record["id"] = str(row["id"])
        record.update(clip_i_cpu=clip_i, csd_cpu=csd, target_rank_cpu=rank)
        out.append(record)
    return out


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def main(argv=None):
    parser = argparse.ArgumentParser(description="A6 CPU metric scoring (clip_i, CSD, rank)")
    parser.add_argument("--input", required=True, type=Path, help="CSV with id,image,reference,style")
    parser.add_argument("--asset-root", required=True, type=Path, help="root for relative paths")
    parser.add_argument("--output", required=True, type=Path, help="output scores CSV")
    parser.add_argument("--device", default="cpu", help="cpu only (default: cpu)")
    parser.add_argument("--threads", default=2, type=int,
                        help=f"torch CPU threads, 1..{MAX_THREADS} (default: 2, the frozen value)")
    args = parser.parse_args(argv)
    if str(args.device).lower() != "cpu":
        parser.error("only --device cpu is supported")
    rows = read_rows(args.input)
    if not rows:
        parser.error(f"no rows in {args.input}")
    started = time.time()
    scorers = load(args.device, args.threads)
    scores = score_rows(scorers, rows, args.asset_root)
    fields = (["id"] if any("id" in record for record in scores) else []) + \
             ["clip_i_cpu", "csd_cpu", "target_rank_cpu"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    with open(tmp, "w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(scores)
    tmp.replace(args.output)
    print(json.dumps({"rows": len(scores), "output": str(args.output),
                      "device": scorers["device"], "threads": scorers["threads"],
                      "seconds": round(time.time() - started, 2)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
