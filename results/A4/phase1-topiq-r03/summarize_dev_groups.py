"""Compare the original and canonical source partitions on the same 429 development IDs."""
import argparse
from collections import Counter,defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

from receiver_coco_assets import atomic,digest


def run(roster,output):
    if digest(roster)!="45c346be492937b53b777a4deec9febb08e0a3f625c8d20539edd7710ea251cb":
        raise ValueError("Expected the isolated decimal-label projection")
    with roster.open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream,strict=True))
    old,new=defaultdict(set),defaultdict(set)
    forward,reverse=defaultdict(set),defaultdict(set)
    for r in rows:
        i,o,n=r["id"],r["weighted_table_group"],r["manifest_group"]
        old[o].add(i);new[n].add(i);forward[o].add(n);reverse[n].add(o)
    counts=Counter()
    for r in rows:
        o,n=r["weighted_table_group"],r["manifest_group"]
        counts[o!=n,old[o]!=new[n]]+=1
    shared=old_only=new_only=0
    for a,b in combinations(rows,2):
        linked_old=a["weighted_table_group"]==b["weighted_table_group"]
        linked_new=a["manifest_group"]==b["manifest_group"]
        shared+=int(linked_old and linked_new)
        old_only+=int(linked_old and not linked_new)
        new_only+=int(linked_new and not linked_old)
    merged=[{"canonical_group":group,"old_group_members":{o:sorted(old[o]) for o in sorted(keys)},
             "n_images":len(new[group])} for group,keys in sorted(reverse.items()) if len(keys)>1]
    result={"n_development_ids":len(rows),"original_groups":len(old),"canonical_groups":len(new),
            "n_unchanged_groups_by_members":len(set(map(frozenset,old.values()))&set(map(frozenset,new.values()))),
            "image_counts":{"same_name_same_members":counts[False,False],"different_name_same_members":counts[True,False],
                            "same_name_different_members":counts[False,True],"different_name_different_members":counts[True,True]},
            "new_groups_by_number_of_original_groups":dict(sorted(Counter(map(len,reverse.values())).items())),
            "old_groups_split_across_new_groups":{g:sorted(v) for g,v in sorted(forward.items()) if len(v)>1},
            "merged_groups_with_original_members":merged,
            "within_group_pairs_of_distinct_ids":{"in_both":shared,"only_old":old_only,"only_canonical":new_only},
            "bootstrap":"canonical manifest source groups across the same 429 IDs",
            "roster_sha256":digest(roster),"code_sha256":digest(Path(__file__))}
    atomic(output,(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roster",type=Path,default=Path(__file__).resolve().parent/"phase14/dev_weighted_labels.csv")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.roster,a.output)
