#!/usr/bin/env python3
"""Summarize Kodak24 same-source, same-rate, same-head pairwise comparisons."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import math
from pathlib import Path
import sys

SOURCES = tuple(f"kodim{index:02d}" for index in range(1, 25))
RATES = {"R020": 0.020, "R055": 0.055, "R120": 0.120, "R160": 0.160}
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")


def load_scores(path, prefix):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = set(reader.fieldnames or [])
        archived = {"source", "tag"}.issubset(fields)
        required = {"style", *(prefix + style for style in STYLES)}
        required.update(("source", "tag") if archived else ("id",))
        if not required.issubset(fields) or len(fields) != len(reader.fieldnames or []):
            raise ValueError(f"{path}: missing columns or duplicate headers")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: malformed row")
            style = row["style"]
            if archived:
                source, tag = row["source"], row["tag"]
            else:
                point, _, id_style = row["id"].partition("/")
                source, _, tag = point.partition("-")
                if style != id_style:
                    raise ValueError(f"{path}:{reader.line_num}: ID style disagrees with row style")
            key = source, tag, style
            if key in scores:
                raise ValueError(f"{path}:{reader.line_num}: duplicate key {key}")
            heads = {head: float(row[prefix + head]) for head in STYLES}
            if not all(math.isfinite(value) for value in heads.values()):
                raise ValueError(f"{path}:{reader.line_num}: nonfinite prediction")
            scores[key] = heads
    grid = set(product(SOURCES, RATES, STYLES))
    if scores.keys() != grid:
        raise ValueError(f"{path}: expected 24 × 4 × 10 grid; "
                         f"{len(grid - scores.keys())} missing, {len(scores.keys() - grid)} extra")
    return scores


def summarize(scores, model):
    margins = defaultdict(list)
    for source, tag, target in product(SOURCES, RATES, STYLES):
        target_score = scores[source, tag, target][target]
        for alternative in STYLES:
            if alternative == target:
                continue
            difference = target_score - scores[source, tag, alternative][target]
            for scope in (("all", "all"), (target, "all"), ("all", tag), (target, tag)):
                margins[scope].append(difference)
    for style, tag in product(("all", *STYLES), ("all", *RATES)):
        differences = margins[style, tag]
        pairs = len(differences)
        wins = sum(value > 0 for value in differences)
        ties = sum(value == 0 for value in differences)
        yield dict(model=model, style=style, tag=tag, target_bpp=RATES.get(tag, ""),
                   sources=len(SOURCES), pairs=pairs, wins=wins, ties=ties,
                   losses=pairs - wins - ties, win_rate=wins / pairs,
                   win_rate_half_ties=(wins + 0.5 * ties) / pairs,
                   mean_margin=math.fsum(differences) / pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nr", type=Path, help="Selected NR topiq_predict.py CSV")
    parser.add_argument("--fr", type=Path, help="Selected FR topiq_predict.py CSV")
    parser.add_argument("--historical-nr", type=Path, help="Archived evaluation/style-v1.csv")
    parser.add_argument("--output", type=Path, required=True, help="New summary CSV")
    args = parser.parse_args()
    inputs = (("nr", args.nr, "prediction_"), ("fr", args.fr, "prediction_"),
              ("historical_nr", args.historical_nr, "style_topiq_nr_"))
    try:
        rows = [row for model, path, prefix in inputs if path is not None
                for row in summarize(load_scores(path, prefix), model)]
        if not rows:
            raise ValueError("Provide --nr, --fr, or --historical-nr")
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            if row["style"] == row["tag"] == "all":
                print(f'{row["model"]}: {row["wins"]:,}/{row["pairs"]:,} '
                      f'({row["win_rate"]:.1%}), {row["ties"]:,} ties')
    except (OSError, ValueError, csv.Error) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
