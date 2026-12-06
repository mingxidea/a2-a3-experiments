"""Score all 1,920 Kodak pairs with the pinned OpenAI CLIP ViT-B/32 image encoder."""
import argparse
from collections import Counter, defaultdict
import importlib.metadata
import importlib.util
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import statistics
from tempfile import TemporaryDirectory

from lpips_score import MASTER_SHA, NEW, OLD, SOURCES, STYLES, check, csv_file, read_table, sha


MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
RATES = tuple(sorted((*OLD, *NEW)))
WEIGHT = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
FILES = {
    "pytorch_model.bin": WEIGHT,
    "config.json": "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "tokenizer_config.json": "34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    "merges.txt": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
}
HISTORY = {
    "results/A3/rd-k32768/score.py": "0fefbaaeae26e6d99419f084402c7481ab3212d7c3e877c0b50c910786bc7fa9",
    "experiments/codec_demo/evaluate.py": "16c66d4973e3988b14e5c9b41e55a75237b778a1de44bc41ca1efee1029dbecf",
    "experiments/codec_demo/fr_supplement.py": "f1bd6da24bd68edad2a0d4eb42ae6c721d62201eebe0e312348bf9abc2eb1474",
    "style_condition/encoders.py": "9bbe3ab61b3655e5eb2a81e08b9ca09b29ca9cd5198ede38be3b3a7221fc47ca",
    "style_condition/metrics.py": "ec3113cbaac5caa7729a269104dc393a39538f2fc93ab3ffd39c527520a128df",
    "preference_model/data.py": "20264e9b079ebecebdc213bd25e51c8a22bea1ef6381db20cd2eaec5d2862095",
    "results/A3/kodak24-new10/a3_kodak24_points.csv": "194db7a3a3417344729019aa6ad5151642c3a45f432c9fbdcbedf83a10653b1b",
    "results/A3/kodak24-new10/evaluation/scores/clip_i.receipt.json": "e6e91f65081feea50c93a815b9eb953bf15fbeda9e52e2fcd64c1dc094803317",
}


def diff_stats(values):
    a = sorted(abs(x) for x in values)
    return dict(n=len(a), signed_mean=statistics.mean(values), signed_min=min(values), signed_max=max(values),
                absolute_mean=statistics.mean(a), absolute_median=statistics.median(a),
                absolute_p95_nearest_rank=a[math.ceil(.95*len(a))-1], absolute_max=a[-1])


def order_changes(rows):
    counts = defaultdict(Counter)
    for source in SOURCES:
        for style in STYLES:
            for left, right in combinations(RATES, 2):
                a, b = rows[source, left, style], rows[source, right, style]
                x = a["clip_i_historical"] if left in OLD else a["clip_i_cpu"]
                y = b["clip_i_historical"] if right in OLD else b["clip_i_cpu"]
                before = (x > y) - (x < y)
                after = (a["clip_i_cpu"] > b["clip_i_cpu"]) - (a["clip_i_cpu"] < b["clip_i_cpu"])
                kind = "old_old" if left in OLD and right in OLD else "new_new" if left in NEW and right in NEW else "old_new"
                outcome = "unchanged" if before == after else "strict_reversal" if before * after == -1 else "tie_transition"
                for c in (counts["all"], counts[kind]):
                    c.update(("total", outcome))
    return {k:{s:v[s] for s in ("total", "unchanged", "strict_reversal", "tie_transition")} for k,v in counts.items()}


def run(args):
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("Expected an isolated CPU process")
    for name, value in FILES.items():
        check(args.model_dir / name, value)
    for name, value in HISTORY.items():
        check(args.old_repo / name, value)
    check(args.master, MASTER_SHA)
    old_root = args.old_repo / "results/A3/kodak24-new10"
    old = read_table(old_root / "a3_kodak24_points.csv", OLD)
    master = read_table(args.master, RATES)
    receipt = json.loads((old_root / "evaluation/scores/clip_i.receipt.json").read_bytes())
    score_source = args.old_repo / "results/A3/rd-k32768/score.py"
    spec = importlib.util.spec_from_file_location("archived_clip_score", score_source)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    protocol = scorer.stamp([sha(score_source), "clip_i", [WEIGHT]])
    if protocol != receipt["protocol"] or list(receipt["weights_sha256"].values()) != [WEIGHT]:
        raise ValueError("OpenAI model SHA or metric protocol disagrees with the original A3 receipt")
    from style_condition import encoders
    if Path(encoders.__file__).resolve() != (args.old_repo / "style_condition/encoders.py").resolve():
        raise ValueError("Encoder did not resolve to the pinned historical checkout")
    encoders.CLIP = args.model_dir
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="clip-i-import-") as tmp:
        # The historical metrics module creates an unused output directory at import.
        os.environ.update(CODEC_PROJECT_ROOT=tmp, HF_HOME=tmp)
        direct = scorer.build("clip_i", Path(tmp) / "hub")

    refs, images = {}, {}
    for key, row in master.items():
        source, tag, style = key
        if (row["id"] != f"{source}-{tag}/{style}"
                or row["asset_set"] != ("original" if tag in OLD else "new")):
            raise ValueError(f"Invalid Kodak item: {key}")
        if tag in OLD and any(row[k] != old[key][k] for k in ("image_sha256", "reference_sha256")):
            raise ValueError(f"Historical input differs: {key}")
        if source not in refs:
            ref = args.new_assets / "results/reference" / f"{source}.png"
            refs[source] = (check(ref, row["reference_sha256"]), row["reference_sha256"])
        if refs[source][1] != row["reference_sha256"]:
            raise ValueError(f"Reference identity differs: {key}")
        path = (args.old_repo / old[key]["image"]) if tag in OLD else (args.new_assets / row["image"])
        images[key] = check(path, row["image_sha256"])

    # Forty original pairs cover all 24 images, four rates and ten styles.
    controls, control_rows = {}, []
    for i, tag in enumerate(OLD):
        for j, style in enumerate(STYLES):
            key = (SOURCES[(10*i+j) % len(SOURCES)], tag, style)
            value = float(direct(images[key], refs[key[0]][0], style)["clip_i"])
            archived = float(old[key]["clip_i"])
            controls[key] = value
            control_rows.append(dict(id=master[key]["id"], source=key[0], tag=tag, style=style,
                                     clip_i_historical=archived, original_entrypoint_cpu=value,
                                     cpu_minus_historical=value-archived))
    ctl = args.output / "clip_i_controls.csv"
    csv_file(ctl, control_rows)
    print(f"40 original entrypoint CPU controls: published-vs-CPU max "
          f"{max(abs(r['cpu_minus_historical']) for r in control_rows):.9g}", flush=True)
    results, errors = {}, []
    for i, source in enumerate(SOURCES, 1):
        for tag in RATES:
            for style in STYLES:
                key = (source, tag, style)
                row = master[key]
                # The archived CLIP scorer encodes this target and reference together, in that order.
                value = controls[key] if key in controls else float(direct(images[key], refs[source][0], style)["clip_i"])
                if not math.isfinite(value) or not -1.000001 <= value <= 1.000001:
                    raise ValueError(f"Invalid cosine similarity for {row['id']}")
                historical = float(old[key]["clip_i"]) if tag in OLD else None
                error = None if historical is None else value-historical
                if error is not None:
                    errors.append(error)
                results[key] = dict(id=row["id"], source=source, style=style, tag=tag, asset_set=row["asset_set"],
                                    installed_bpp=row["installed_bpp"], image_sha256=row["image_sha256"],
                                    reference_sha256=row["reference_sha256"], clip_i_historical=historical,
                                    clip_i_cpu=value, cpu_minus_historical=error)
        print(f"CLIP-I {i*80}/1920 ({source})", flush=True)
    path = args.output / "clip_i_eight_rates.csv"
    csv_file(path, list(results.values()))
    output = dict(
        rows=len(results), historical_rows=len(old), new_rows=len(results)-len(old), device="cpu",
        model=MODEL, model_revision=REVISION, model_files_sha256=FILES, input_code_sha256=HISTORY,
        historical_receipt_weight_scope=["pytorch_model.bin"],
        config_provenance="The seven auxiliary files match the Git blob IDs of the model preparation code's pinned revision",
        image_preprocessor=json.loads((args.model_dir / "preprocessor_config.json").read_bytes()),
        metric="target and reference encoded together as a batch of two; dot of 512-dimensional image projections, L2-normalized in float64 then cast to float32",
        higher_is_closer_to_reference=True, historical_protocol=protocol, source_manifest_sha256=MASTER_SHA,
        python=platform.python_version(), machine=platform.machine(), threads=torch.get_num_threads(),
        packages={k:importlib.metadata.version(k) for k in ("transformers","torch","torchvision","numpy","Pillow","tokenizers")},
        script_sha256=sha(Path(__file__)), controls_csv_sha256=sha(ctl), full_csv_sha256=sha(path),
        controls=dict(n=len(controls), sources=len({k[0] for k in controls}), styles=len(STYLES), rates=len(OLD),
                      cpu_minus_historical=diff_stats([r["cpu_minus_historical"] for r in control_rows])),
        old_cpu_minus_historical=diff_stats(errors), same_source_style_rank_changes=order_changes(results),
        cpu_mean_clip_i_by_rate={t:statistics.mean(results[s,t,st]["clip_i_cpu"] for s in SOURCES for st in STYLES)
                                 for t in RATES})
    receipt_file = args.output / "clip_i_receipt.json"
    staged = receipt_file.with_suffix(".json.part")
    staged.write_text(json.dumps(output,sort_keys=True,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    staged.replace(receipt_file)
    print(json.dumps(dict(sha=output["full_csv_sha256"], old_error=output["old_cpu_minus_historical"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old-repo", "master", "new-assets", "model-dir", "output"):
        p.add_argument("--"+name, type=lambda s:Path(s).resolve(strict=True), required=True)
    run(p.parse_args())
