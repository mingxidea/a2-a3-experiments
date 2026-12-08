#!/usr/bin/env python3
"""aggregate_a6.py -- self-contained aggregation layer for the A6 12-rate study.

Reproduces the published A5 Kodak24 8-rate aggregates from a per-image metrics
table (self-check), and re-uses the exact same statistics to aggregate a future
A6 per-image table (12 rate tags, 24 sources x 10 styles = 240 images per tag).

Contract (copied from results/A5/kodak24-pareto-8rate/build_tables.py):
  * two-level equal-weight aggregation: mean over the 10 styles of a source,
    then mean over the 24 sources;
  * 10,000 paired bootstrap resamples over the 24 sources, percentile 95% CI,
    fixed seed 20261208;
  * std across the 24 source-level means with ddof=1;
  * paired contrasts resample the same source indices for both arms.

Usage
-----
  # mandatory self-check against the published 8-rate table
  python aggregate_a6.py --points kodak24_8rate_full_metrics_r03.csv \
      --published table1_kodak24_8rate_main.csv --out-dir selfcheck

  # future A6 run (also writes the benchmark/frontier tables)
  python aggregate_a6.py --points a6_points.csv --baselines baselines_all.csv \
      --out-dir OUT

  # preview from the archived 8-rate points (A3 arm = 8 tags, no R_text)
  python aggregate_a6.py --points kodak24_8rate_full_metrics_r03.csv \
      --out-dir preview_archived8

Only numpy + matplotlib (for the figures module) are required; this module
itself needs only numpy and the standard library.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Constants of the published contract -- do not change
# --------------------------------------------------------------------------- #
SEED = 20261208
N_SOURCES = 24
N_DRAWS = 10000
DRAWS = np.random.default_rng(SEED).integers(0, N_SOURCES, (N_DRAWS, N_SOURCES))

MAIN = (
    "installed_bpp", "first_use_bpp", "dino_cls", "dino_patch4x4_mean",
    "dino_patch_p20", "dino_mix", "lpips_cpu", "official_topiq_nr_cpu",
    "liqe_cpu", "clip_i_cpu", "csd_cpu", "csd_top1", "csd_mean_rank",
    "nr_r03_target_style_score", "nr_r03_selectivity",
)
DERIVED = ("csd_top1", "csd_mean_rank", "nr_r03_selectivity")
STAT_KEYS = ("mean", "std", "ci95_low", "ci95_high")
STATS = tuple(f"{m}_{k}" for m in MAIN for k in STAT_KEYS)

# 12 rate tags of the A6 arm, ordered by budget (R_text is the 0-bpp anchor)
TAGS_12 = ("R_text", "R005", "R0075", "R010", "R015", "R020", "R035",
           "R055", "R080", "R120", "R160", "R220")
BUDGETS = (0.005, 0.0075, 0.010, 0.015, 0.020, 0.035, 0.055, 0.080,
           0.120, 0.160, 0.220)
FAMILIES = ("A3", "vtm_yuv444", "mbt2018", "cheng2020-anchor")
FRONTIER_METRICS = ("dino_mix", "dino_cls", "lpips_cpu",
                    "official_topiq_nr_cpu", "liqe_cpu")
HIGHER_IS_BETTER = {m: True for m in MAIN}
HIGHER_IS_BETTER.update({"lpips_cpu": False, "csd_mean_rank": False,
                         "installed_bpp": False, "first_use_bpp": False})

CONTRASTS = (("R005", "R_text"), ("R0075", "R005"),
             ("R010", "R0075"), ("R010", "R015"))


# --------------------------------------------------------------------------- #
# Small IO helpers
# --------------------------------------------------------------------------- #
def read_rows(path):
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _cell(v):
    if isinstance(v, (bool, np.bool_)):
        return "True" if bool(v) else "False"
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if v is None:
        return ""
    return str(v)


def write_rows(path, rows, columns=None):
    rows = list(rows)
    if not rows:
        raise SystemExit(f"refusing to write empty table {path}")
    cols = list(columns or dict.fromkeys(k for r in rows for k in r))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in cols])
    return path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def natural_key(s):
    return tuple(int(t) if t.isdigit() else t.lower()
                 for t in re.split(r"(\d+)", str(s)))


def fnum(row, key, default=float("nan")):
    v = row.get(key, "")
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def parse_tag_budget(tag):
    """'R_text' -> 0.0; 'R015' -> 0.015; 'R0075' -> 0.0075."""
    tag = str(tag)
    if tag.lower() in ("r_text", "rtext", "text", "r_text0"):
        return 0.0
    m = re.fullmatch(r"R(\d+)", tag)
    if not m:
        raise ValueError(f"cannot parse rate tag {tag!r}")
    digits = m.group(1)
    if len(digits) <= 3:
        return int(digits) / 1000.0
    return int(digits) / 10 ** len(digits)


# --------------------------------------------------------------------------- #
# Statistics -- bit-for-bit the published convention
# --------------------------------------------------------------------------- #
def stats24(values):
    x = np.asarray(values, dtype=float).reshape(-1)
    if x.shape != (N_SOURCES,) or not np.isfinite(x).all():
        raise ValueError(f"expected {N_SOURCES} finite source-level values, got {x}")
    ci = np.quantile(x[DRAWS].mean(axis=1), [0.025, 0.975])
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)),
            "ci95_low": float(ci[0]), "ci95_high": float(ci[1])}


def paired_stats(a, b):
    """Paired bootstrap over sources: resample the same 24 indices for both arms."""
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.shape != (N_SOURCES,) or b.shape != (N_SOURCES,):
        raise ValueError("paired_stats needs 24 source-level values per arm")
    d = a - b
    ci = np.quantile(d[DRAWS].mean(axis=1), [0.025, 0.975])
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "delta": float(d.mean()), "delta_std": float(d.std(ddof=1)),
            "ci95_low": float(ci[0]), "ci95_high": float(ci[1])}


# --------------------------------------------------------------------------- #
# Per-image table -> per-source cells with the derived metrics
# --------------------------------------------------------------------------- #
COLUMN_ALIASES = {
    "installed_bpp": ("installed_bpp", "actual_bpp", "bpp"),
    "first_use_bpp": ("first_use_bpp", "first_use"),
    "official_topiq_nr_cpu": ("official_topiq_nr_cpu", "topiq_nr_cpu", "topiq_nr"),
    "liqe_cpu": ("liqe_cpu", "liqe"),
    "csd_cpu": ("csd_cpu", "csd"),
    "clip_i_cpu": ("clip_i_cpu", "clip_i"),
}
RANK_COLUMNS = ("target_rank_cpu", "target_rank")
SCORE_COLUMN = "nr_r03_target_style_score"


def _apply_aliases(rows):
    cols = set(rows[0])
    for dst, candidates in COLUMN_ALIASES.items():
        if dst in cols and all(str(r.get(dst, "")).strip() != "" for r in rows[:1]):
            continue
        for src in candidates:
            if src in cols:
                for r in rows:
                    if str(r.get(dst, "")).strip() == "":
                        r[dst] = r[src]
                break


def add_derived(rows):
    """csd_top1, csd_mean_rank, nr_r03_selectivity exactly as build_tables.py."""
    cells = defaultdict(list)
    for r in rows:
        cells[(r["tag"], r["source"])].append(r)
    rank_col = next((c for c in RANK_COLUMNS if c in rows[0]), None)
    if rank_col is None:
        raise SystemExit(f"points table lacks any of {RANK_COLUMNS}")
    warn_own = 0
    for (tag, source), cell in cells.items():
        styles = [r["style"] for r in cell]
        if len(cell) != 10 or len(set(styles)) != 10:
            raise SystemExit(f"cell {tag}/{source} has {len(cell)} rows / "
                             f"{len(set(styles))} styles, expected 10")
        pred_col = {s: f"nr_r03_prediction_{s}" for s in styles}
        missing = [c for c in pred_col.values() if c not in cell[0]]
        if missing:
            raise SystemExit(f"points table lacks nr_r03 prediction columns: {missing}")
        for r in cell:
            rank = int(round(fnum(r, rank_col)))
            if not 1 <= rank <= 22:
                raise SystemExit(f"rank out of range for {r.get('id', r['style'])}: {rank}")
            r["csd_top1"] = float(rank == 1)
            r["csd_mean_rank"] = float(rank)
            own = fnum(r, SCORE_COLUMN)
            pred = fnum(r, pred_col[r["style"]])
            if not np.isfinite(own):
                own = pred
            elif abs(own - pred) > 1e-9:
                warn_own += 1
            others = [fnum(q, pred_col[r["style"]]) for q in cell if q["style"] != r["style"]]
            r["nr_r03_selectivity"] = float(
                np.mean([(own > s) + 0.5 * (own == s) for s in others]))
    if warn_own:
        print(f"[warn] {warn_own} rows: {SCORE_COLUMN} differs from the matching "
              f"nr_r03_prediction_<style> by >1e-9", file=sys.stderr)
    return rows


def load_points(path):
    rows = read_rows(path)
    if not rows:
        raise SystemExit(f"empty points table {path}")
    _apply_aliases(rows)
    required = ["source", "style", "tag", "installed_bpp", "first_use_bpp"] + \
               [m for m in MAIN if m not in DERIVED]
    missing = [c for c in required if c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} is missing required columns: {missing}")
    add_derived(rows)
    return rows


def group_by(rows, *keys):
    out = defaultdict(list)
    single = len(keys) == 1
    for r in rows:
        out[r[keys[0]] if single else tuple(r[k] for k in keys)].append(r)
    return out


# --------------------------------------------------------------------------- #
# Core aggregation
# --------------------------------------------------------------------------- #
def tag_source_means(rows):
    """tag -> ordered [(source, {metric: mean over the 10 styles})]."""
    by_tag = group_by(rows, "tag")
    result = {}
    for tag, rs in by_tag.items():
        cells = group_by(rs, "source")
        ordered = sorted(cells, key=lambda s: natural_key(s))
        means = []
        for source in ordered:
            cell = cells[source]
            means.append((source,
                          {m: float(np.mean([fnum(r, m) for r in cell])) for m in MAIN}))
        result[tag] = means
    return result


def summary_table(rows, tags):
    """One row per tag with mean/std/ci95_low/ci95_high per metric."""
    per_tag = tag_source_means(rows)
    out = []
    for tag in tags:
        if tag not in per_tag:
            raise SystemExit(f"tag {tag!r} not found in points table "
                             f"(have {sorted(per_tag)})")
        means = per_tag[tag]
        if len(means) != N_SOURCES:
            raise SystemExit(f"tag {tag} has {len(means)} sources, expected {N_SOURCES}")
        row = {"tag": tag, "budget": parse_tag_budget(tag),
               "sources": len(means), "styles": 10,
               "images": len(means) * 10, "seed": SEED}
        for met in MAIN:
            for k, v in stats24([m[met] for _, m in means]).items():
                row[f"{met}_{k}"] = v
        out.append(row)
    out.sort(key=lambda r: r["installed_bpp_mean"])
    return out


# --------------------------------------------------------------------------- #
# Paired per-image contrasts
# --------------------------------------------------------------------------- #
def _tag_image_values(rows, tag, metrics=MAIN):
    vals = {}
    for r in rows:
        if r["tag"] != tag:
            continue
        key = (r["source"], r["style"])
        if key in vals:
            raise SystemExit(f"duplicate image key {key} in tag {tag}")
        vals[key] = {m: fnum(r, m) for m in metrics}
    return vals


def paired_contrasts(rows, contrasts=CONTRASTS, metrics=MAIN):
    have = {r["tag"] for r in rows}
    out = []
    for tag_a, tag_b in contrasts:
        missing = [t for t in (tag_a, tag_b) if t not in have]
        if missing:
            print(f"[warn] skipping contrast {tag_a} - {tag_b}: missing tag(s) {missing}",
                  file=sys.stderr)
            continue
        va = _tag_image_values(rows, tag_a, metrics)
        vb = _tag_image_values(rows, tag_b, metrics)
        if set(va) != set(vb):
            raise SystemExit(f"image keys differ between {tag_a} and {tag_b}")
        if len(va) != 240:
            raise SystemExit(f"expected 240 paired images, got {len(va)}")
        keys = sorted(va, key=lambda k: (natural_key(k[0]), natural_key(k[1])))
        sources = []
        for source, _style in keys:
            if not sources or sources[-1] != source:
                sources.append(source)
        if len(sources) != N_SOURCES:
            raise SystemExit(f"expected {N_SOURCES} sources, got {len(sources)}")
        for met in metrics:
            a = np.array([va[k][met] for k in keys], dtype=float)
            b = np.array([vb[k][met] for k in keys], dtype=float)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                print(f"[warn] non-finite values in {tag_a}-{tag_b}/{met}", file=sys.stderr)
            src_a, src_b = [], []
            for source in sources:
                mask = np.array([k[0] == source for k in keys])
                src_a.append(a[mask].mean())
                src_b.append(b[mask].mean())
            st = paired_stats(src_a, src_b)
            higher = HIGHER_IS_BETTER[met]
            diff = (a - b) if higher else (b - a)
            wins = int((diff > 0).sum())
            ties = int((diff == 0).sum())
            losses = int((diff < 0).sum())
            out.append({
                "contrast": f"{tag_a} - {tag_b}", "metric": met,
                "mean_a": st["mean_a"], "mean_b": st["mean_b"], "delta": st["delta"],
                "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"],
                "ci95_contains_zero": bool(st["ci95_low"] <= 0.0 <= st["ci95_high"]),
                "wins": wins, "ties": ties, "losses": losses, "n_pairs": int(a.size),
                "higher_is_better": bool(higher), "seed": SEED,
            })
    return out


# --------------------------------------------------------------------------- #
# Codec families and budget frontiers
# --------------------------------------------------------------------------- #
def codec_family(codec, variant=""):
    s = f"{codec or ''} {variant or ''}".lower()
    if "a3" in s:
        return "A3"
    if "vtm" in s:
        return "vtm_yuv444"
    if "mbt" in s:
        return "mbt2018"
    if "cheng" in s:
        return "cheng2020-anchor"
    return str(codec)


def _finite_mean(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _finite_std(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def make_setting(codec, variant, setting, per_source_rows, metrics=FRONTIER_METRICS):
    """per_source_rows: {source: {metric: source-level mean}} plus bpp list."""
    sources = sorted(per_source_rows, key=natural_key)
    coverage = len(sources)
    entry = {"codec": str(codec), "codec_family": codec_family(codec, variant),
             "variant": str(variant), "setting": str(setting),
             "coverage_sources": coverage, "metrics": {}}
    for met in metrics:
        vals = [per_source_rows[s].get(met, float("nan")) for s in sources]
        if coverage == N_SOURCES and np.isfinite(vals).all():
            entry["metrics"][met] = stats24(vals)
        else:
            entry["metrics"][met] = {
                "mean": _finite_mean(vals), "std": _finite_std(vals),
                "ci95_low": float("nan"), "ci95_high": float("nan")}
    bpps = [v for s in sources for v in per_source_rows[s].get("__bpp__", [])]
    maxs = [v for s in sources for v in per_source_rows[s].get("__max_bpp__", [])]
    entry["mean_bpp"] = _finite_mean(bpps)
    entry["max_bpp"] = max(maxs) if maxs else float("nan")
    return entry


def settings_from_point_rows(rows, codec="A3", variant="A3", budget_attr=None):
    """Group an A3-style per-image table by tag -> one setting per tag."""
    metrics = FRONTIER_METRICS
    out = []
    by_tag = group_by(rows, "tag")
    for tag in sorted(by_tag, key=parse_tag_budget):
        rs = by_tag[tag]
        cells = group_by(rs, "source")
        per_source = {}
        for source, cell in cells.items():
            per_source[source] = {
                m: float(np.mean([fnum(r, m) for r in cell])) for m in metrics}
            per_source[source]["__bpp__"] = [fnum(r, "installed_bpp") for r in cell]
            per_source[source]["__max_bpp__"] = [fnum(r, "installed_bpp") for r in cell]
        out.append(make_setting(codec, variant, tag, per_source, metrics))
    return out


def distinct_baseline_rows(rows):
    """Retain one measurement per point and one name per physical 24-source setting."""
    hash_fields = ("reference_sha256", "bitstream_sha256", "sha256")

    def preference(row):
        # Fixed protocol priority, independent of the metric values being compared.
        return (sum(np.isfinite(fnum(row, k)) for k in FRONTIER_METRICS),
                row.get("variant") == "a6_ultralow",
                sum(bool(row.get(k)) for k in hash_fields))

    unique = {}
    for row in rows:
        key = (row["codec"], row["setting"], row["source"])
        prev = unique.get(key)
        if prev is not None:
            if float(row["bpp"]) != float(prev["bpp"]) or any(
                    prev.get(k) and row.get(k) and prev[k] != row[k] for k in hash_fields):
                raise ValueError(f"Inconsistent packet or image under baseline key {key}")
            if preference(row) <= preference(prev):
                continue
        unique[key] = row

    by_name = group_by(unique.values(), "codec", "setting")
    canonical = {}
    merged = set()
    for name, points in sorted(by_name.items()):
        if ({p["source"] for p in points} != {f"kodim{i:02}" for i in range(1, 25)}
                or not all(all(p.get(k) for k in hash_fields) for p in points)):
            continue
        signature = (codec_family(name[0]), tuple(sorted(
            (p["source"], float(p["bpp"]), *(p[k] for k in hash_fields)) for p in points)))
        previous = canonical.get(signature)
        if previous is None:
            canonical[signature] = name
            continue
        winner = max((previous, name),
                     key=lambda n: tuple(sum(c) for c in zip(*(preference(p) for p in by_name[n]))))
        alias = name if winner == previous else previous
        canonical[signature] = winner
        merged.add(alias)
        print(f"[info] identical 24-source setting {alias} -> {winner}", file=sys.stderr)
    return [p for name, points in by_name.items() if name not in merged for p in points]


def settings_from_baseline_rows(rows):
    """Group baseline per-image rows by (codec, setting) -> settings."""
    metrics = FRONTIER_METRICS
    groups = group_by(distinct_baseline_rows(rows), "codec", "setting")
    out = []
    for (codec, setting), rs in groups.items():
        cells = group_by(rs, "source")
        per_source = {}
        for source, cell in cells.items():
            per_source[source] = {
                m: _finite_mean([fnum(r, m) for r in cell]) for m in metrics}
            per_source[source]["__bpp__"] = [fnum(r, "bpp") for r in cell]
            per_source[source]["__max_bpp__"] = [fnum(r, "max_bpp", fnum(r, "bpp")) for r in cell]
        variant = rs[0].get("variant", "")
        out.append(make_setting(codec, variant, setting, per_source, metrics))
    return out


def flatten_settings(settings):
    rows = []
    for s in settings:
        for met, st in s["metrics"].items():
            rows.append({
                "codec": s["codec"], "codec_family": s["codec_family"],
                "setting": s["setting"], "variant": s["variant"], "metric": met,
                "mean_bpp": s["mean_bpp"], "max_bpp": s["max_bpp"],
                "mean": st["mean"], "std": st["std"],
                "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"],
                "coverage_sources": s["coverage_sources"], "seed": SEED,
            })
    return rows


def budget_frontier_rows(settings, budgets=BUDGETS, families=FAMILIES,
                         selected_by="dino_mix"):
    """Best single setting per (budget, family) that stays at/below the budget.

    Ranking: full 24/24 coverage first, then the `selected_by` metric (higher is
    better), then lower mean bpp, then setting name.  If no setting of a family
    reaches 24/24 at a budget the best partial setting is still reported and
    `coverage_sources < 24` flags it.
    """
    out = []
    for budget in budgets:
        for family in families:
            fam = [s for s in settings if s["codec_family"] == family]
            cand = [s for s in fam
                    if np.isfinite(s["max_bpp"]) and s["max_bpp"] <= budget + 1e-15
                    and np.isfinite(s["metrics"].get(selected_by, {}).get("mean",
                                                                         float("nan")))]
            row = {"budget": budget, "codec": family, "selected_by": selected_by,
                   "coverage_sources": 0, "coverage_full": False,
                   "eligible_settings": len(cand), "n_settings_total": len(fam),
                   "setting": "", "variant": "", "codec_variant": "", "note": "",
                   "actual_bpp_mean": float("nan"), "actual_bpp_max": float("nan"),
                   "dino_mix_mean": float("nan"), "lpips_mean": float("nan"),
                   "official_topiq_nr_mean": float("nan"), "liqe_mean": float("nan"),
                   "seed": SEED}
            if not cand:
                row["note"] = ("no setting of this family stays at or below "
                               "the budget")
            if cand:
                def key(s):
                    v = s["metrics"].get(selected_by, {}).get("mean", float("nan"))
                    sign = -1.0 if selected_by == "lpips_cpu" else 1.0
                    return (0 if s["coverage_sources"] == N_SOURCES else 1,
                            -s["coverage_sources"], -sign * (v if np.isfinite(v) else -1e9),
                            s["mean_bpp"], s["setting"])
                best = min(cand, key=key)
                row.update({
                    "setting": best["setting"], "variant": best["variant"],
                    "codec_variant": best["codec"],
                    "coverage_sources": best["coverage_sources"],
                    "coverage_full": best["coverage_sources"] == N_SOURCES,
                    "actual_bpp_mean": best["mean_bpp"],
                    "actual_bpp_max": best["max_bpp"],
                    "dino_mix_mean": best["metrics"]["dino_mix"]["mean"],
                    "lpips_mean": best["metrics"]["lpips_cpu"]["mean"],
                    "official_topiq_nr_mean": best["metrics"]["official_topiq_nr_cpu"]["mean"],
                    "liqe_mean": best["metrics"]["liqe_cpu"]["mean"],
                })
                if best["coverage_sources"] < N_SOURCES:
                    row["note"] = (f"partial coverage: best available setting "
                                   f"covers {best['coverage_sources']}/24 sources")
            out.append(row)
    return out


# --------------------------------------------------------------------------- #
# Baseline loading (archived A5 repo data + future A6 ultra-low CSV folders)
# --------------------------------------------------------------------------- #
BPP_ALIASES = ("bpp", "actual_bpp", "installed_bpp", "bits_per_pixel")
MAXBPP_ALIASES = ("max_bpp", "max_actual_bpp", "max_installed_bpp")
METRIC_ALIASES = {
    "dino_mix": ("dino_mix",),
    "dino_cls": ("dino_cls",),
    "lpips_cpu": ("lpips_cpu", "lpips"),
    "official_topiq_nr_cpu": ("official_topiq_nr_cpu", "official_topiq_nr",
                              "topiq_nr_cpu", "topiq_nr"),
    "liqe_cpu": ("liqe_cpu", "liqe"),
}


def merge_dino(rows, drows, strict=True):
    idx = {(r["source"], r["codec"], r["setting"]): r for r in drows}
    missing = []
    merged = 0
    for row in rows:
        k = (row["source"], row["codec"], row["setting"])
        d = idx.get(k)
        if d is None:
            missing.append(k)
            continue
        for f in ("dino_cls", "dino_mix", "dino_patch4x4_mean", "dino_patch_p20"):
            if f in d and str(d[f]).strip() != "":
                row[f] = float(d[f])
        merged += 1
    if missing:
        msg = (f"[warn] {len(missing)} baseline rows have no DINO match "
               f"(e.g. {missing[:2]})")
        if strict:
            raise SystemExit(msg.replace("[warn]", "[error]"))
        print(msg, file=sys.stderr)
    return merged


def _normalise_baseline_rows(rows, codec_default="unknown"):
    out = []
    for r in rows:
        codec = r.get("codec") or r.get("base_codec") or codec_default
        setting = r.get("setting") or r.get("name") or ""
        source = r.get("source") or r.get("image") or ""
        if not source or not setting:
            continue
        bpp = next((fnum(r, c) for c in BPP_ALIASES if str(r.get(c, "")).strip() != ""),
                   float("nan"))
        max_bpp = next((fnum(r, c) for c in MAXBPP_ALIASES
                        if str(r.get(c, "")).strip() != ""), bpp)
        if not np.isfinite(bpp):
            continue
        row = {"source": source, "codec": codec, "setting": setting,
               "variant": r.get("variant", ""), "bpp": bpp,
               "max_bpp": max_bpp if np.isfinite(max_bpp) else bpp,
               "base_codec": r.get("base_codec", codec)}
        row.update({k: r.get(k, "") for k in ("reference_sha256", "bitstream_sha256", "sha256")})
        for dst, aliases in METRIC_ALIASES.items():
            val = next((fnum(r, a) for a in aliases if str(r.get(a, "")).strip() != ""),
                       float("nan"))
            row[dst] = val
        out.append(row)
    return out


def load_repo_baselines(repo):
    """Archived A5 conventional-codec measurements (809 base + 264 extension)."""
    repo = Path(repo)
    out = repo / "results/A5/kodak24-pareto-8rate"
    a2 = repo / "results/A2-codec-demo/baselines-resampled-kodak24"
    base = read_rows(a2 / "measurements_resampled_kodak24.csv") + \
        read_rows(a2 / "measurements_native_kodak24_under_024.csv")
    merge_dino(base, read_rows(out / "baselines_kodak24_dino_spatial.csv"))
    ext = read_rows(out / "extension_scored.csv")
    drows = [r for f in sorted(out.glob("extension*_dino.csv")) for r in read_rows(f)]
    merge_dino(ext, drows)
    rows = []
    for src in (base, ext):
        for r in src:
            rows.append({
                "source": r["source"], "codec": r["codec"],
                **{k: r.get(k, "") for k in ("reference_sha256", "bitstream_sha256", "sha256")},
                "setting": r["setting"], "variant": r.get("variant", ""),
                "base_codec": r.get("base_codec", r["codec"]),
                "bpp": float(r["bpp"]), "max_bpp": float(r["bpp"]),
                "dino_mix": fnum(r, "dino_mix"), "dino_cls": fnum(r, "dino_cls"),
                "lpips_cpu": fnum(r, "lpips_cpu", fnum(r, "lpips")),
                "official_topiq_nr_cpu": fnum(r, "official_topiq_nr_cpu",
                                              fnum(r, "topiq_nr")),
                "liqe_cpu": fnum(r, "liqe_cpu", fnum(r, "liqe")),
            })
    print(f"[info] archived baselines: {len(base)} base + {len(ext)} extension rows",
          file=sys.stderr)
    return rows


def _infer_codec_from_path(path):
    name = f"{Path(path).parent.name}/{Path(path).name}".lower()
    for token, fam in (("vtm", "vtm_yuv444"), ("mbt", "mbt2018"),
                       ("cheng", "cheng2020-anchor")):
        if token in name:
            return fam
    return Path(path).stem


def load_extra_baselines(dirs, warn=True):
    """Tolerant loader for the A6 ultra-low baseline folders.

    Per-image manifests (e.g. ``/root/a6/baselines/vtm/baselines_vtm_ultralow.csv``)
    are accepted as soon as they have ``source`` plus a bpp column.  Metric
    columns may be absent or NaN because a separate scoring pass appends them:
    rows without any metric are skipped and the number of skipped settings is
    printed.  ``bpp`` is always used verbatim (never recomputed from payload
    bytes) and is only audited against ``bitstream_bytes*8/(width*height)``.
    Aggregate/metadata CSVs without a ``source`` column are ignored.
    """
    paths = []
    for d in dict.fromkeys(Path(d) for d in dirs):
        if not d.exists():
            if warn:
                print(f"[warn] baseline directory missing, skipped: {d}", file=sys.stderr)
            continue
        paths += sorted(d.rglob("*.csv"))
    if not paths:
        if warn:
            print("[warn] no ultra-low baseline CSVs found", file=sys.stderr)
        return []
    parsed = []
    collected = []
    n_rows = n_scored = n_files = 0
    settings_all, settings_scored = set(), set()
    for p in paths:
        try:
            rows = read_rows(p)
        except Exception as exc:  # unreadable / malformed
            print(f"[warn] cannot read {p}: {exc}", file=sys.stderr)
            continue
        if not rows:
            print(f"[warn] empty baseline csv, skipped: {p}", file=sys.stderr)
            continue
        cols = set(rows[0])
        if "source" not in cols or not any(c in cols for c in BPP_ALIASES):
            print(f"[info] {p.name}: aggregate/metadata table (no per-image "
                  f"source+bpp), ignored", file=sys.stderr)
            continue
        n_files += 1
        norm = _normalise_baseline_rows(rows, _infer_codec_from_path(p))
        if not norm:
            print(f"[warn] {p.name}: no usable rows (need source/setting/bpp), skipped",
                  file=sys.stderr)
            continue
        if {"bitstream_bytes", "width", "height"} <= cols:
            audit = []
            for orig in rows:
                w, h = fnum(orig, "width"), fnum(orig, "height")
                bpp = next((fnum(orig, c) for c in BPP_ALIASES
                            if str(orig.get(c, "")).strip() != ""), float("nan"))
                if np.isfinite(w) and np.isfinite(h) and w > 0 and h > 0 and np.isfinite(bpp):
                    audit.append(abs(bpp - fnum(orig, "bitstream_bytes") * 8.0 / (w * h)))
            if audit:
                print(f"[info] {p.name}: bpp used verbatim; max |bpp - "
                      f"bitstream_bytes*8/(w*h)| = {max(audit):.3e}", file=sys.stderr)
        key = lambda r: (r["codec"], r["setting"])
        s_all = {key(r) for r in norm}
        scored = [r for r in norm if any(np.isfinite(r[m]) for m in METRIC_ALIASES)]
        s_scored = {key(r) for r in scored}
        n_rows += len(norm)
        n_scored += len(scored)
        settings_all |= s_all
        settings_scored |= s_scored
        print(f"[info] {p.name}: {len(norm)} rows / {len(s_all)} settings; "
              f"{len(scored)} rows scored -> {len(s_scored)} settings usable, "
              f"{len(s_all) - len(s_scored)} settings skipped (no metrics yet)",
              file=sys.stderr)
        collected += scored
    best = {}
    dups = 0
    for r in collected:
        k = (r["codec"], r["setting"], r["source"])
        old = best.get(k)
        if old is None:
            best[k] = r
            continue
        dups += 1
        if sum(np.isfinite(r[m]) for m in METRIC_ALIASES) > \
                sum(np.isfinite(old[m]) for m in METRIC_ALIASES):
            best[k] = r
    if dups:
        print(f"[warn] dropped {dups} duplicate (codec, setting, source) rows, "
              f"kept the most-scored copy", file=sys.stderr)
    parsed = list(best.values())
    print(f"[info] extra baselines: {n_files} manifest(s), {n_rows} rows, "
          f"{len(settings_all)} settings; {len(settings_scored)} usable, "
          f"{len(settings_all) - len(settings_scored)} skippable (unscored)",
          file=sys.stderr)
    return parsed


# --------------------------------------------------------------------------- #
# Self-check against the published table1
# --------------------------------------------------------------------------- #
def selfcheck(points_path, published_path, out_dir):
    published = read_rows(published_path)
    tags = [r["tag"] for r in published]
    rows = load_points(points_path)
    reproduced = summary_table(rows, tags)
    write_rows(Path(out_dir) / "table1_reproduced.csv", reproduced,
               ["tag", "budget", "sources", "styles", "images"] + list(STATS))
    rep = {r["tag"]: r for r in reproduced}
    columns = {}
    overall = 0.0
    worst = (None, None)
    for col in STATS:
        diffs = []
        for pub in published:
            tag = pub["tag"]
            d = abs(float(pub[col]) - rep[tag][col])
            diffs.append((d, tag))
            if d > overall:
                overall, worst = d, (col, tag)
        md, mtag = max(diffs)
        pub_row = next(p for p in published if p["tag"] == mtag)
        columns[col] = {
            "max_abs_diff": md,
            "n_compared": len(published),
            "worst_tag": mtag,
            "published": float(pub_row[col]),
            "reproduced": float(rep[mtag][col]),
        }
    derived = {m: {"max_abs_diff": max(columns[f"{m}_{k}"]["max_abs_diff"]
                                       for k in STAT_KEYS),
                   "columns": {k: columns[f"{m}_{k}"]["max_abs_diff"] for k in STAT_KEYS}}
               for m in DERIVED}
    score_gap = 0.0
    for r in rows:
        own = fnum(r, SCORE_COLUMN)
        pred = fnum(r, "nr_r03_prediction_" + r["style"])
        if np.isfinite(own) and np.isfinite(pred):
            score_gap = max(score_gap, abs(own - pred))
    tag_ok = [r["tag"] for r in reproduced] == tags
    if worst[0] is None:
        worst = (STATS[0], published[0]["tag"])
    result = {
        "generated_by": "aggregate_a6.py",
        "seed": SEED,
        "bootstrap": {"draws": N_DRAWS, "resample": "sources (24), paired",
                      "percentile_ci": [2.5, 97.5],
                      "rng": "np.random.default_rng(20261208).integers(0,24,(10000,24))"},
        "tolerance": 1e-12,
        "points": {"path": str(points_path), "sha256": sha256(points_path),
                   "rows": len(rows)},
        "published": {"path": str(published_path), "sha256": sha256(published_path),
                      "rows": len(published)},
        "tags": tags,
        "tag_order_matches": tag_ok,
        "overall_max_abs_diff": overall,
        "worst_column": worst[0],
        "worst_tag": worst[1],
        "passed": bool(overall <= 1e-12 and tag_ok),
        "n_stat_columns": len(STATS),
        "n_comparisons": len(STATS) * len(published),
        "max_abs_diff_by_column": {c: columns[c]["max_abs_diff"] for c in STATS},
        "columns": {c: columns[c] for c in STATS},
        "derived_metrics": derived,
        "nr_r03_target_vs_matching_prediction_max_abs": score_gap,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "selfcheck.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=False)
        f.write("\n")
    print(f"\n=== self-check vs {Path(published_path).name}")
    print(f"{'column':42s} {'max|Δ|':>10s}  worst tag")
    for c in STATS:
        print(f"{c:42s} {columns[c]['max_abs_diff']:10.3e}  {columns[c]['worst_tag']}")
    print(f"{'OVERALL':42s} {overall:10.3e}")
    print(f"PASS (<=1e-12): {result['passed']}")
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", type=Path, required=True,
                    help="per-image metrics table (A6 points or archived A4 file)")
    ap.add_argument("--published", type=Path,
                    help="published table1 CSV; enables the mandatory self-check")
    ap.add_argument("--baselines", type=Path,
                    help="optional combined baseline per-image CSV")
    ap.add_argument("--baseline-dir", type=Path, action="append", default=[],
                    help="folder with future ultra-low baseline CSVs "
                         "(default: /root/a6/baselines/vtm and /learned)")
    ap.add_argument("--repo", type=Path, default=Path("/root/repo"), help="repo checkout")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--summary-name", default=None)
    ap.add_argument("--no-repo-baselines", action="store_true")
    ap.add_argument("--no-frontiers", action="store_true")
    ap.add_argument("--selfcheck-only", action="store_true")
    ap.add_argument("--strict-tags", action="store_true",
                    help="require exactly the 12 A6 rate tags")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_points(args.points)
    present = []
    for tag in TAGS_12:
        if any(r["tag"] == tag for r in rows):
            present.append(tag)
    all_tags = sorted({r["tag"] for r in rows}, key=parse_tag_budget)
    print(f"[info] points: {len(rows)} rows, tags: {all_tags}", file=sys.stderr)
    print(f"[info] seed = {SEED}", file=sys.stderr)
    if args.strict_tags:
        missing = [t for t in TAGS_12 if t not in present]
        if missing:
            raise SystemExit(f"missing A6 tags: {missing}")

    result = None
    if args.published:
        result = selfcheck(args.points, args.published, args.out_dir)
        if args.selfcheck_only:
            return 0 if result["passed"] else 1

    tags = [t for t in TAGS_12 if t in present] if present else all_tags
    summary_name = args.summary_name
    if summary_name is None:
        summary_name = ("summary_12rate_full_spectrum.csv"
                        if set(tags) == set(TAGS_12) else
                        f"summary_{len(tags)}rate_full_spectrum.csv")
    summary = summary_table(rows, tags)
    write_rows(args.out_dir / summary_name, summary,
               ["tag", "budget", "sources", "styles", "images", "seed"] + list(STATS))
    print(f"[info] wrote {summary_name} ({len(summary)} rows)")

    # paired contrasts
    contrasts = paired_contrasts(rows)
    if len(contrasts) == len(CONTRASTS) * len(MAIN):
        write_rows(args.out_dir / "paired_gains_ultralow.csv", contrasts,
                   ["contrast", "metric", "mean_a", "mean_b", "delta", "ci95_low",
                    "ci95_high", "ci95_contains_zero", "wins", "ties", "losses",
                    "n_pairs", "higher_is_better", "seed"])
        print("[info] wrote paired_gains_ultralow.csv")
    else:
        print("[warn] paired_gains_ultralow.csv not written: need all four "
              "contrasts (R_text/R005/R0075/R010/R015)", file=sys.stderr)

    if args.no_frontiers:
        return 0

    settings = settings_from_point_rows(rows)
    baseline_dirs = args.baseline_dir or [Path("/root/a6/baselines/vtm"),
                                          Path("/root/a6/baselines/learned")]
    bros = []
    if not args.no_repo_baselines:
        bros += load_repo_baselines(args.repo)
    if args.baselines:
        bros += _normalise_baseline_rows(read_rows(args.baselines))
    bros += load_extra_baselines(baseline_dirs)
    settings += settings_from_baseline_rows(bros)
    if not settings:
        raise SystemExit("no settings available for the frontier tables")
    flat = flatten_settings(settings)
    write_rows(args.out_dir / "frontier_settings_all.csv", flat,
               ["codec", "codec_family", "setting", "variant", "metric", "mean_bpp",
                "max_bpp", "mean", "std", "ci95_low", "ci95_high",
                "coverage_sources", "seed"])
    fronts = budget_frontier_rows(settings)
    write_rows(args.out_dir / "benchmark_005_to_220_frontiers.csv", fronts,
               ["budget", "codec", "setting", "variant", "codec_variant",
                "selected_by", "coverage_sources", "coverage_full", "note",
                "eligible_settings", "n_settings_total", "dino_mix_mean",
                "lpips_mean", "official_topiq_nr_mean", "liqe_mean",
                "actual_bpp_mean", "actual_bpp_max", "seed"])
    print(f"[info] wrote benchmark_005_to_220_frontiers.csv "
          f"({len(fronts)} rows) and frontier_settings_all.csv ({len(flat)} rows)")
    cov = sum(1 for f in fronts if f["coverage_full"])
    print(f"[info] budget/family cells with 24/24 coverage: {cov}/{len(fronts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
