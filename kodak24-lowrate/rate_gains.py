#!/usr/bin/env python3
"""Compare adjacent Kodak24 rate points with paired source bootstrap intervals."""

import argparse
import csv
from itertools import combinations, product
import math
from pathlib import Path
from random import Random
from statistics import quantiles

from dinov2_scores import archived_scores, mean
from score_results import (NEW_RATES, OLD_RATES, SOURCES, STYLES, WORKSPACE,
                           check_grid, load_scores, merge, row_id, write_csv)

METRICS = ("installed_bpp", "first_use_bpp", "dinov2", "nr_target_style_score",
           "fr_target_style_score", "fr_content_prediction")
RATES = OLD_RATES | NEW_RATES


def read_rows(path, columns, rates):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        required = {"source", "tag", "style", "id", "image_sha256", "reference_sha256", *columns}
        if not required.issubset(header) or len(set(header)) != len(header):
            raise ValueError(f"{path}: invalid score columns")
        for row in reader:
            key = row["source"], row["tag"], row["style"]
            if key in records or row["id"] != row_id(key) or None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed or duplicate observation")
            for field in columns:
                row[field] = float(row[field])
                if not math.isfinite(row[field]):
                    raise ValueError(f"{path}:{reader.line_num}: nonfinite {field}")
            records[key] = row
    check_grid(records, rates, path)
    return records


def align(new, old, dino, archived):
    records = new | old
    references = {}
    for key, record in records.items():
        semantic = dino[key]
        if any(record[field] != semantic[field] for field in ("image_sha256", "reference_sha256")):
            raise ValueError(f"DINOv2 and preference prediction asset mismatch: {key}")
        source = key[0]
        reference = record["reference_sha256"]
        if references.setdefault(source, reference) != reference:
            raise ValueError(f"Expected one common source image for {source}")
        value = semantic["dinov2"]
        if not -1 <= value <= 1 or (key in archived and archived[key] != value):
            raise ValueError(f"Invalid or changed archived DINOv2 score: {key}")
        if semantic["batch"] != ("old" if key[1] in OLD_RATES else "new"):
            raise ValueError(f"Incorrect DINOv2 batch label: {key}")
        if not 0 < record["installed_bpp"] <= record["first_use_bpp"]:
            raise ValueError(f"Invalid installed/first-use actual bpp: {key}")
        if any(not 0 <= record[name] <= 1 for name in METRICS[3:]):
            raise ValueError(f"Invalid preference prediction: {key}")
        record["dinov2"] = value
    return records


def same_style_order(records, rate_pairs, draws, seed):
    """Count strict agreement with DINOv2 for variants of one source and style."""
    scopes = {"all_rates": rate_pairs,
              "original_rates": [pair for pair in rate_pairs if all(tag in OLD_RATES for tag in pair)]}
    scopes.update({f"{left}_vs_{right}": [(left, right)] for left, right in rate_pairs})
    summary = []
    for scope, pairs in scopes.items():
        if not pairs:
            continue
        eligible = [0] * len(SOURCES)
        correct = {metric: [0] * len(SOURCES) for metric in METRICS[3:]}
        ties = dict.fromkeys(correct, 0)
        for index, source in enumerate(SOURCES):
            for (left, right), style in product(pairs, STYLES):
                a = records[source, left, style]
                b = records[source, right, style]
                dino_delta = b["dinov2"] - a["dinov2"]
                if dino_delta == 0:
                    continue
                eligible[index] += 1
                for metric in correct:
                    delta = b[metric] - a[metric]
                    correct[metric][index] += delta * dino_delta > 0
                    ties[metric] += delta == 0
        total = sum(eligible)
        comparisons = len(pairs) * len(STYLES) * len(SOURCES)
        denoms = [sum(eligible[i] for i in draw) for draw in draws]
        for metric, counts in correct.items():
            fractions = [sum(counts[i] for i in draw) / denom
                         for draw, denom in zip(draws, denoms) if denom]
            tails = quantiles(fractions, n=40, method="inclusive") if len(fractions) >= 2 else [None]
            summary.append(dict(scope=scope, metric=metric, pairs=comparisons, dino_ties=comparisons-total,
                                eligible=total, agree=sum(counts), model_ties=ties[metric],
                                agreement=sum(counts)/total if total else None, ci_low=tails[0],
                                ci_high=tails[-1], sources=len(SOURCES), samples=len(draws),
                                valid_draws=len(fractions), seed=seed))
    return summary


def summarize(records, rates, samples, seed):
    by_source = {}
    for tag, source in product(rates, SOURCES):
        rows = [records[source, tag, style] for style in STYLES]
        by_source[tag, source] = {metric: mean([row[metric] for row in rows]) for metric in METRICS}

    totals = [
        dict(tag=tag, target_bpp=nominal, sources=len(SOURCES), observations=len(SOURCES) * len(STYLES),
             **{metric: mean([by_source[tag, source][metric] for source in SOURCES])
                for metric in METRICS})
        for tag, nominal in rates.items()
    ]
    totals.sort(key=lambda row: row["installed_bpp"])
    rng = Random(seed)
    draws = [rng.choices(range(len(SOURCES)), k=len(SOURCES)) for _ in range(samples)]
    intervals = []
    differences = []
    for left, right in zip(totals, totals[1:]):
        from_tag, to_tag = left["tag"], right["tag"]
        pair = dict(from_tag=from_tag, to_tag=to_tag)
        source_deltas = [
            {metric: by_source[to_tag, source][metric] - by_source[from_tag, source][metric]
             for metric in METRICS}
            for source in SOURCES
        ]
        differences.extend(dict(**pair, source=source, **delta)
                           for source, delta in zip(SOURCES, source_deltas))
        for metric in METRICS:
            deltas = [row[metric] for row in source_deltas]
            tails = quantiles([mean([deltas[index] for index in draw]) for draw in draws],
                              n=40, method="inclusive")
            intervals.append(dict(**pair, metric=metric, from_mean=left[metric], to_mean=right[metric],
                                  delta=mean(deltas), ci_low=tails[0], ci_high=tails[-1],
                                  sources=len(SOURCES), samples=samples, seed=seed))
    pairs = list(combinations([row["tag"] for row in totals], 2))
    return totals, intervals, differences, same_style_order(records, pairs, draws, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "dinov2", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=WORKSPACE / "fr-r02/archive/kodak24")
    parser.add_argument("--old-nr", type=Path, default=WORKSPACE / "results-r01/kodak24/nr.csv")
    parser.add_argument("--old-fr", type=Path, default=WORKSPACE / "results-fr-r02/Kodak24-FR.csv")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    try:
        inventory, archived = archived_scores(args.archive.resolve(strict=True))
        old = merge(inventory, load_scores(args.old_nr, inventory, False, False),
                    load_scores(args.old_fr, inventory, True, False))
        new = read_rows(args.scores, tuple(metric for metric in METRICS if metric != "dinov2"), NEW_RATES)
        dino = read_rows(args.dinov2, ("dinov2",), RATES)
        records = align(new, old, dino, archived)
        rates, intervals, differences, order = summarize(records, RATES, args.samples, args.seed)
        args.output.mkdir()
        for name, rows in (("rate_points.csv", rates), ("adjacent_intervals.csv", intervals),
                           ("adjacent_source_deltas.csv", differences), ("same_style_order.csv", order)):
            write_csv(args.output / name, rows)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
