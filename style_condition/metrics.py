"""Retrieval / prototype metrics with artist-cluster bootstrap (R1, plan section 3)."""
from __future__ import annotations
import numpy as np


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def map_at_r(features, labels, groups=None, exclude_same_group=False):
    """Per-query MAP@R. With exclude_same_group, gallery items sharing the query's group
    (artist) are removed entirely, so a style match cannot be earned by artist identity."""
    f = normalize(features); labels = np.asarray(labels); n = len(labels)
    sims = f @ f.T
    out = np.full(n, np.nan)
    for q in range(n):
        mask = np.ones(n, bool); mask[q] = False
        if exclude_same_group:
            mask &= np.asarray(groups) != groups[q]
        idx = np.flatnonzero(mask)
        rel = labels[idx] == labels[q]
        r = int(rel.sum())
        if r == 0:
            continue
        order = np.argsort(-sims[q, idx], kind="stable")[:r]
        hits = rel[order]
        precision = np.cumsum(hits) / np.arange(1, r + 1)
        out[q] = float((precision * hits).sum() / r)
    return out


def prototype_top1(query_features, query_labels, prototypes, prototype_labels):
    s = normalize(query_features) @ normalize(prototypes).T
    pred = np.asarray(prototype_labels)[s.argmax(1)]
    return (pred == np.asarray(query_labels)).astype(float)


def cluster_bootstrap(values, groups, n=1000, seed=20261117):
    """Mean of per-item values; resample whole groups (artists). NaNs ignored."""
    values = np.asarray(values, float); groups = np.asarray(groups)
    keep = ~np.isnan(values); values, groups = values[keep], groups[keep]
    uniq = np.unique(groups); index = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed); stats = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        stats.append(values[np.concatenate([index[g] for g in pick])].mean())
    return float(values.mean()), *map(float, np.percentile(stats, [2.5, 97.5]))


def paired_cluster_bootstrap(a, b, groups, n=1000, seed=20261117):
    """CI of mean(a-b) over items valid in both, resampling groups with shared indices."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    return cluster_bootstrap((a - b)[keep], np.asarray(groups)[keep], n, seed)
