"""Analyze local A/B response CSVs. Python standard library only."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

AXES = ('bpp', 'dino_mix', 'nr_r03', 'fr_r03_content', 'fr_r03_joint')


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def sign(value):
    return (value > 0) - (value < 0)


def binomial(n, k):
    if not n:
        return None
    numerator = 2 * sum(math.comb(n, j) for j in range(min(k, n-k) + 1))
    return min(1, numerator / (1 << n))


def fit_logistic(observations):
    """A-side choice, two RMS-scaled A-B score differences, no intercept, ridge=1."""
    if not observations:
        return {'status':'no_decisive_votes'}
    scale = [math.sqrt(sum(x[j]**2 for x, _ in observations)/len(observations)) for j in (0, 1)]
    if min(scale) <= 1e-12:
        return {'status':'insufficient_variation'}
    obs = [([x[j]/scale[j] for j in (0, 1)], y) for x, y in observations]
    weights = [0., 0.]
    for _ in range(100):
        grad = list(weights)
        h00, h01, h11 = 1., 0., 1.
        for (x0,x1), y in obs:
            t = max(-40., min(40., weights[0]*x0 + weights[1]*x1))
            p = 1/(1 + math.exp(-t))
            grad[0] += (p-y)*x0
            grad[1] += (p-y)*x1
            v = p*(1-p)
            h00 += v*x0*x0
            h01 += v*x0*x1
            h11 += v*x1*x1
        det = h00*h11-h01*h01
        step = [(h11*grad[0]-h01*grad[1])/det, (h00*grad[1]-h01*grad[0])/det]
        weights = [w-d for w,d in zip(weights,step)]
        if max(map(abs,step)) < 1e-9:
            break
    return dict(status='fitted', decisive_votes=len(obs), ridge=1, axes=['style','content'],
                rms=scale, standardized_coefficients=weights, raw_coefficients=[w/s for w,s in zip(weights,scale)],
                standardized_style_over_content=weights[0]/weights[1] if abs(weights[1])>1e-10 else None)


def summarize(items):
    result = {}
    for axis in AXES:
        votes = defaultdict(list)
        for pid,human,deltas in items:
            if human and deltas[axis]:
                votes[pid].append(int(human == sign(deltas[axis])))
        flat = [v for group in votes.values() for v in group]
        margins = [2*sum(vals)-len(vals) for vals in votes.values()]
        majority = [int(v>0) for v in margins if v]
        result[axis] = dict(eligible=len(flat), agreement=sum(flat)/len(flat) if flat else None,
                            agreeing=sum(flat), majority_pairs=len(majority), majority_agreeing=sum(majority),
                            pair_majority_binomial_p=binomial(len(majority),sum(majority)))
    high = sum(h==sign(d['bpp']) for _,h,d in items if h)
    ties = sum(h==0 for _,h,_ in items)
    return dict(votes=len(items), high=high, low=len(items)-ties-high, tie=ties,
                high_fraction_all=high/len(items) if items else None, metrics=result)


def analyze(key, paths):
    by_id = {r['pair_id']:r for r in key}
    if len(by_id) != len(key):
        raise ValueError('Duplicate pair IDs in key')
    groups = defaultdict(list)
    observations, seen, viewers = [], {}, set()
    for path in paths:
        for row in read(path):
            pid,viewer,choice = row['pair_id'],row['participant_id'],row['choice']
            if pid not in by_id or choice not in ('A','B','tie') or not viewer:
                raise ValueError(f'Unknown ID, viewer or choice in {path}: {pid}')
            k = by_id[pid]
            if row['audit_id'] != k['audit_id']:
                raise ValueError('Response belongs to a different audit')
            token = (viewer,pid)
            if token in seen:
                if seen[token] != choice:
                    raise ValueError(f'Conflicting exports for participant/pair {token}')
                continue
            seen[token] = choice
            viewers.add(viewer)
            deltas = {m:float(k['A_'+m])-float(k['B_'+m]) for m in AXES}
            human = {'A':1,'B':-1,'tie':0}[choice]
            for g in ('all',k['transition'],'conflict' if k['conflict']=='1' else 'other'):
                groups[g].append((pid,human,deltas))
            if human:
                observations.append(((deltas['nr_r03'],deltas['dino_mix']),int(human>0)))
    return dict(participants=len(viewers), unique_votes=len(seen),
                note='Ties count in preference proportions, and are excluded from binary agreement and fit. Two-sided binomial tests use one majority per pair, omit tied majorities, and assume independent pairs. Shared sources and participants can induce dependence. Conflict-enriched sampling limits generalization.',
                groups={g:summarize(groups[g]) for g in ['all','015-055','055-120','120-220','conflict','other']},
                logistic=fit_logistic(observations))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('responses', nargs='+', type=Path)
    parser.add_argument('--key', type=Path, default=Path(__file__).with_name('human_rate_audit_pairs_key.csv'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = json.dumps(analyze(read(args.key),args.responses), ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output+'\n', encoding='utf-8')
    else:
        print(output)
