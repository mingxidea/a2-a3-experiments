"""Audit style and rate shortcuts in the frozen eight-rate Kodak24 predictions."""

import argparse
import csv
import hashlib
import io
import json
import os
from itertools import combinations, permutations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
RATES = ("R015", "R020", "R035", "R055", "R080", "R120", "R160", "R220")
OLD = ("R020", "R055", "R120", "R160")
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
SHAPE = (len(SOURCES), len(RATES), len(STYLES))
STYLE = np.arange(len(STYLES))
SCORES_SHA = "2c6b7faf90fb852b8e93400d916e8a1fd4f816c1a10e86f09b4fc12892bd1bbd"
PAIRED_SHA = "f67d0d7d6850734d7a97e431b20811253727964c5bae50bef8abba4013860324"
ORDER_SHA = "abf312f961c07ca256874680b0761403c2b96c783108b4d37c27bb0278c8e796"


def read_csv(path, expected_sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"SHA-256 differs from expected input: {path}")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError(f"Missing or duplicate column names: {path}")
    rows = list(reader)
    if any(None in r or None in r.values() for r in rows):
        raise ValueError(f"Inconsistent number of columns: {path}")
    return rows


def grid(rows):
    lookup = {r["id"]: r for r in rows}
    keys = [f"{source}-{rate}/{style}" for source in SOURCES for rate in RATES for style in STYLES]
    if len(rows) != len(keys) or set(lookup) != set(keys):
        raise ValueError("Expected exactly one row for each source, rate and target style")
    return [lookup[key] for key in keys]


def numeric(rows, fields, shape, low, high):
    a = np.array([[float(r[f]) for f in fields] for r in rows]).reshape(shape)
    if not np.isfinite(a).all() or (a < low).any() or (a > high).any():
        raise ValueError(f"Invalid values in {fields}")
    return a


def head_scores(rows, prefix):
    return numeric(rows, [prefix + style for style in STYLES], SHAPE + (len(STYLES),), 0., 1.)


def target_head(a):
    return a[:, :, STYLE, STYLE]


def load_scores(path, r03_path, r03_sha):
    rows = grid(read_csv(path, SCORES_SHA))
    refs = {}
    for r in rows:
        if r["id"] != f"{r['source']}-{r['tag']}/{r['style']}":
            raise ValueError(f"Source, rate or style disagrees with ID: {r['id']}")
        if len(bytes.fromhex(r["image_sha256"])) != 32 or len(bytes.fromhex(r["reference_sha256"])) != 32:
            raise ValueError(f"Invalid asset digest: {r['id']}")
        if refs.setdefault(r["source"], r["reference_sha256"]) != r["reference_sha256"]:
            raise ValueError(f"Source reference changed across variants: {r['source']}")
    if len(set(refs.values())) != len(SOURCES):
        raise ValueError("Canonical references must be distinct")
    bits = numeric(rows, ["installed_bpp"], SHAPE, 0., 1.)
    if not (np.diff(bits, axis=1) > 0).all():
        raise ValueError("Actual delivered rates do not strictly increase in nominal order")
    dino = numeric(rows, ["dinov2"], SHAPE, -1., 1.)
    heads = {"nr_r01": head_scores(rows, "nr_prediction_"),
             "fr_r02_joint": head_scores(rows, "fr_prediction_")}
    for key, prefix in (("nr_r01", "nr"), ("fr_r02_joint", "fr")):
        published = numeric(rows, [prefix + "_target_style_score"], SHAPE, 0., 1.)
        if not np.array_equal(target_head(heads[key]), published):
            raise ValueError(f"{prefix} target scores differ from their ten-head diagonal")
    content = {"fr_r02_content": numeric(rows, ["fr_content_prediction"], SHAPE, 0., 1.)}
    if r03_path is not None:
        extra = grid(read_csv(r03_path, r03_sha))
        for src, new in zip(rows, extra):
            for field in ("id", "image_sha256", "reference_sha256"):
                if src[field] != new[field]:
                    raise ValueError(f"R03 {field} differs for {src['id']}")
        for key in ("nr_r03", "fr_r03_style", "fr_r03_joint"):
            heads[key] = head_scores(extra, key + "_prediction_")
        content["fr_r03_content"] = numeric(extra, ["fr_r03_content_prediction"], SHAPE, 0., 1.)
    return rows, refs, bits, dino, heads, content


class SourceBootstrap:
    """Shared source draws; pooled ratios retain varying pair counts across sources."""

    def __init__(self, n, seed):
        self.weights = np.random.default_rng(seed).multinomial(
            len(SOURCES), np.full(len(SOURCES), 1. / len(SOURCES)), size=n)

    def ratio(self, numerator, denominator):
        counts = self.weights @ denominator
        valid = counts > 0
        total = int(denominator.sum())
        if not total:
            return {"estimate": None, "ci95": None, "valid_draws": 0}
        samples = (self.weights @ numerator)[valid] / counts[valid]
        return {"estimate": float(numerator.sum() / total),
                "ci95": np.quantile(samples, [.025, .975]).tolist(),
                "valid_draws": int(valid.sum())}


def per_source(a):
    return a.reshape(len(SOURCES), -1).sum(axis=1)


def compare(margins, eligible, bootstrap, *, half_ties=False, contrasts=()):
    """Positive margin denotes a win. Every contrast uses the same eligible pairs."""
    denominators = per_source(eligible)
    results, wins = {}, {}
    credit = .5 if half_ties else 0.
    for name, values in margins.items():
        if values.shape != eligible.shape:
            raise ValueError(f"Unaligned margins for {name}")
        strict = per_source((values > 0) & eligible)
        tied = per_source((values == 0) & eligible)
        wins[name] = strict + credit * tied
        results[name] = {
            "strict_wins": int(strict.sum()), "score_ties": int(tied.sum()),
            **bootstrap.ratio(wins[name], denominators),
        }
    deltas = {f"{a}_minus_{b}": bootstrap.ratio(wins[a] - wins[b], denominators)
              for a, b in contrasts if a in wins and b in wins}
    return {"pairs": int(eligible.size), "eligible": int(denominators.sum()),
            "sources_with_eligible_pairs": int((denominators > 0).sum()),
            "metrics": results, "paired_differences": deltas}


def style_varying(rows, heads, bootstrap):
    pairs = np.asarray(list(permutations(STYLE, 2)))
    own, other = pairs.T
    margins = {name: a[:, :, own, own] - a[:, :, other, own] for name, a in heads.items()}
    shape = margins["nr_r01"].shape
    # A hypothetical scorer reading only the generator's target label can solve this task.
    margins["requested_style_only"] = np.ones(shape)
    for model, column in (("nr_r01", "nr_style_win_fraction"), ("fr_r02_joint", "fr_style_win_fraction")):
        m = margins[model].reshape(SHAPE + (len(STYLES) - 1,))
        rates = ((m > 0).sum(-1) + .5 * (m == 0).sum(-1)) / (len(STYLES) - 1)
        if not np.array_equal(rates, numeric(rows, [column], SHAPE, 0., 1.)):
            raise ValueError(f"Independent style pairing differs from {column}")
    return compare(margins, np.ones(shape, dtype=bool), bootstrap, half_ties=True,
                   contrasts=(("fr_r02_joint", "nr_r01"), ("fr_r03_joint", "fr_r02_joint"),
                              ("nr_r03", "nr_r01"), ("fr_r03_style", "fr_r03_joint")))


def rate_analysis(heads, content, bits, dino, bootstrap):
    pairs = list(combinations(range(len(RATES)), 2))
    lo, hi = np.asarray(pairs).T
    scores = {key: target_head(a) for key, a in heads.items()}
    scores.update(content)
    scores["bitrate_only"] = bits
    # Style-only metadata predicts equal scores within the same source/style group.
    scores["requested_style_only"] = np.zeros_like(bits)
    raw = {name: a[:, hi] - a[:, lo] for name, a in scores.items()}
    similarity = dino[:, hi] - dino[:, lo]
    oriented = {key: x * np.sign(similarity) for key, x in raw.items()}
    positive = similarity > 0
    conflict = positive & (raw["nr_r01"] < 0)
    contrasts = [(key, base) for key in content.keys() | heads.keys()
                 for base in ("nr_r01", "bitrate_only") if key != base]
    contrasts.extend((("fr_r02_content", "fr_r02_joint"), ("fr_r03_joint", "fr_r02_joint"),
                      ("nr_r03", "nr_r01"), ("fr_r03_content", "fr_r02_content"),
                      ("fr_r03_style", "fr_r03_joint")))
    contrasts = sorted(set(contrasts))
    full = compare(oriented, similarity != 0, bootstrap, contrasts=contrasts)
    full["by_dino_direction_at_higher_rate"] = {
        key: compare(oriented, mask, bootstrap, contrasts=contrasts)
        for key, mask in (("higher", positive), ("lower", similarity < 0))
    }
    subset = compare(oriented, conflict, bootstrap, contrasts=contrasts)
    freq = per_source(conflict)
    subset["fraction_of_all_pairs"] = bootstrap.ratio(freq, per_source(np.ones_like(conflict)))
    subset["fraction_of_dino_improving_pairs"] = bootstrap.ratio(freq, per_source(positive))
    subset["higher_rate_has_higher_dino"] = int(positive.sum())
    subset["by_style"] = {name: int(conflict[:, :, i].sum()) for i, name in enumerate(STYLES)}
    subset["by_rate_pair"] = {f"{RATES[i]}_{RATES[j]}": int(conflict[:, k].sum())
                              for k, (i, j) in enumerate(pairs)}
    return full, subset


def reference_controls(path, refs, dino, bootstrap):
    """Use archived, same-model tier predictions throughout for this four-rate control."""
    rows = read_csv(path, PAIRED_SHA)
    tiers = ("matched", "mismatched", "degraded")
    parts = {(r["id"], r["tier"]): r for r in rows}
    count = len(SOURCES) * len(OLD) * len(STYLES) * len(tiers)
    if len(parts) != count or len(rows) != count:
        raise ValueError("Incomplete or duplicate archived reference panel")
    arrays = {}
    degraded_hashes = {}
    for tier in tiers:
        chunk, scores = [], {}
        for i, src in enumerate(SOURCES):
            reference = SOURCES[(i + 1) % len(SOURCES)] if tier == "mismatched" else src
            for tag in OLD:
                for style in STYLES:
                    r = parts[f"{src}-{tag}/{style}", tier]
                    sha = r["reference_sha256"]
                    if r["reference_source"] != reference:
                        raise ValueError(f"Unexpected reference source: {r['id']} {tier}")
                    if tier == "degraded":
                        if sha in refs.values() or degraded_hashes.setdefault(src, sha) != sha:
                            raise ValueError("Expected one separate degraded image per source")
                    elif sha != refs[reference]:
                        raise ValueError(f"Unexpected reference digest: {r['id']} {tier}")
                    chunk.append(dict(r, fr_r01_style=r["original_" + style], fr_r02_joint=r["selected_" + style]))
        for name, col in (("fr_r01_style", "fr_r01_style"), ("fr_r02_joint", "fr_r02_joint"),
                          ("fr_r02_content", "content_prediction")):
            scores[name] = numeric(chunk, [col], (len(SOURCES), len(OLD), len(STYLES)), 0., 1.)
        arrays[tier] = scores

    old_dino = dino[:, [RATES.index(t) for t in OLD]]
    lo, hi = np.asarray(list(combinations(range(len(OLD)), 2))).T
    direction = np.sign(old_dino[:, hi] - old_dino[:, lo])
    levels = {}
    for tier in tiers[1:]:
        margins = {name: a - arrays[tier][name] for name, a in arrays["matched"].items()}
        levels[tier] = compare(margins, np.ones_like(old_dino, dtype=bool), bootstrap)
    order = {}
    contrasts = []
    for tier, models in arrays.items():
        for name, a in models.items():
            key = name + "_" + tier
            order[key] = (a[:, hi] - a[:, lo]) * direction
            if tier != "matched":
                contrasts.append((name + "_matched", key))
    return {"nominal_rates": list(OLD), "targets": count // len(tiers),
            "same_image_matched_score_exceeds_alternate": levels,
            "same_style_rate_order_by_reference": compare(order, direction != 0, bootstrap, contrasts=contrasts)}


def atomic_json(path, data):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as s:
        temp = Path(s.name)
        try:
            json.dump(data, s, indent=2, allow_nan=False, ensure_ascii=False)
            s.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def main():
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=repo / "kodak24-lowrate/results/八档逐图评分.csv")
    parser.add_argument("--reference-controls", type=Path, default=repo / "results-fr-r02/kodak-paired.csv")
    parser.add_argument("--published-order", type=Path, help="defaults beside --scores under evaluation/rate-gains")
    parser.add_argument("--r03-scores", type=Path, help="full 1,920-row frozen R03 prediction CSV")
    parser.add_argument("--r03-sha256", help="expected SHA-256 of the frozen R03 CSV")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.r03_scores) != bool(args.r03_sha256):
        parser.error("Supply both --r03-scores and --r03-sha256")
    rows, refs, bits, dino, heads, content = load_scores(args.scores, args.r03_scores, args.r03_sha256)
    bootstrap = SourceBootstrap(10000, args.seed)
    styles = style_varying(rows, heads, bootstrap)
    rates, conflict = rate_analysis(heads, content, bits, dino, bootstrap)
    published = args.published_order or args.scores.parent / "evaluation/rate-gains/same_style_order.csv"
    names = {"nr_target_style_score": "nr_r01", "fr_target_style_score": "fr_r02_joint",
             "fr_content_prediction": "fr_r02_content"}
    checks = {}
    for old in read_csv(published, ORDER_SHA):
        if old["scope"] == "all_rates":
            key = names[old["metric"]]
            agree = rates["metrics"][key]["strict_wins"]
            if agree != int(old["agree"]) or rates["eligible"] != int(old["eligible"]):
                raise ValueError("Independent rate pairing differs from published counts")
            checks[key] = agree
    if set(checks) != set(names.values()):
        raise ValueError("Missing published agreement benchmark")
    controls = reference_controls(args.reference_controls, refs, dino, bootstrap)
    report = {
        "dataset": {"base_commit": "cf686308fca429bbd9e042c56f3af7f981dcfe65", "rows": len(rows),
                    "styles": list(STYLES), "rates": list(RATES), "sources": list(SOURCES),
                    "scores_sha256": SCORES_SHA, "reference_controls_sha256": PAIRED_SHA,
                    "published_order_sha256": ORDER_SHA, "r03_scores_sha256": args.r03_sha256},
        "bootstrap": {"unit": "Kodak source, paired across all models and all conditions",
                      "samples": 10000, "seed": args.seed, "ci": "2.5% and 97.5% percentile",
                      "estimand": "pooled wins divided by eligible pairs in each source-cluster resample"},
        "definitions": {
            "style_varying": "same source/rate, one fixed preference head, requested output versus each other style; ties count 0.5",
            "rate_varying": "all 28 rate pairs within source/style; direction from DINOv2 against the original source; skip DINO ties, model ties receive zero credit",
            "conflict": "higher delivered rate has strictly higher matched DINOv2 and strictly lower frozen R01 NR target-style score",
            "requested_style_only": "metadata-only equality of requested generation style and queried preference style",
            "bitrate_only": "metadata-only scorer always prefers the variant with more delivered bits",
            "reference_controls": "old four rates and original tier archive; same outputs and models, original, cyclic wrong source or fixed degraded source; clusters condition on this permutation",
        },
        "published_rate_agreement_counts_reproduced": checks, "style_varying": styles,
        "rate_varying": rates, "conflict_slice": conflict, "four_rate_reference_controls": controls,
    }
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
