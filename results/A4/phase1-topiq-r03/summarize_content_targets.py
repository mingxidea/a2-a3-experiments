"""Describe the archived Omni continuous target support and the grouping fields available to train."""
import argparse
from collections import Counter,defaultdict
from dataclasses import fields
import json
from pathlib import Path

import numpy as np

import fit_isolated_inputs as isolated
import fr_r03_content as fit
from receiver_coco_assets import atomic


def distribution(v):
    a=np.asarray(v,dtype=float)
    return dict(n=len(a),unique=len(np.unique(a)),exact_zero=int((a==0).sum()),exact_one=int((a==1).sum()),
                mean=float(a.mean()),sd=float(a.std()),
                quantile={str(q):float(np.quantile(a,q)) for q in (0,.10,.25,.50,.75,.90,1)})


def compare_members(values):
    members=list(values)
    equal=0
    for x in members:
        _,counts=np.unique(x,return_counts=True)
        equal+=sum(int(n)*(int(n)-1)//2 for n in counts)
    total=sum(len(x)*(len(x)-1)//2 for x in members)
    return dict(pairs=total,tied_target_pairs=equal,strictly_orderable_pairs=total-equal)


def main(output):
    rows=isolated.roster(fit.HERE/"train_dev.json")
    pairs=fit.load_pairs(rows,fit.ARCHIVE_ROOT)
    data=dict(archive_sha256=fit.ARCHIVE_SHA256,manifest_sha256=isolated.MANIFEST_SHA,
              code_sha256=fit.digest(Path(__file__)),tiers=list(fit.CORE),split_statistics={})
    for split,rr in pairs.items():
        grouped=defaultdict(list);variants=defaultdict(list)
        by_style=defaultdict(list)
        author={r["id"]:r["author_style"] for r in rows[split]}
        for r in rr:
            grouped[r.group].append(r.content[2]);variants[r.degraded_variant].append(r.content[2]);by_style[author[r.id]].append(r.content[2])
        c=np.asarray([r.content for r in rr])
        data["split_statistics"][split]=dict(n_ids=len(rr),n_groups=len(grouped),source_group_size_histogram=dict(sorted(Counter(map(len,grouped.values())).items())),
            labels={k:distribution(c[:,i]) for i,k in enumerate(fit.CORE)},
            degraded_by_variant={k:distribution(v) for k,v in sorted(variants.items())},
            degraded_by_author={k:distribution(v) for k,v in sorted(by_style.items())},
            all_degraded_id_pairs=compare_members([c[:,2]]),same_source_degraded_id_pairs=compare_members(grouped.values()),
            stored_pair_fields=[f.name for f in fields(rr[0])],manifest_fields=sorted(rows[split][0]))
    atomic(output,(json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args().output)
