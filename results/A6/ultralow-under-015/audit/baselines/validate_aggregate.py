"""Independent oracle for strict budget winners, with the unmodified pipeline for comparison."""
import csv
import collections
import hashlib
import importlib.util
import importlib.machinery
import json
import math
from pathlib import Path
from statistics import fmean
import sys
root=Path("/root/a6")
raw=root/"baselines/baselines_ultralow_scored.csv"
def module(name,path):
    spec=importlib.util.spec_from_loader(name,importlib.machinery.SourceFileLoader(name,str(path))); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
installed=root/"tables/aggregate_a6.py"
backup=installed.with_name("aggregate_a6.py.pre-stream-dedup.e9a2324a1f78")
old=module("old",backup if backup.exists() else installed)
new=module("new",Path(sys.argv[1]) if len(sys.argv)>1 else installed)
repo=Path("/root/repo")
dirs=[root/"baselines/vtm",root/"baselines/learned"]
def collect(lib):
    a=lib.load_repo_baselines(repo); b=lib._normalise_baseline_rows(lib.read_rows(raw)); e=lib.load_extra_baselines(dirs)
    assert (len(a),len(b),len(e))==(1073,528,0)
    return a,b,e
a,b,e=collect(new); oa,ob,oe=collect(old)
assert len(new.distinct_baseline_rows(a+b+e))==1553
assert len(new.distinct_baseline_rows(a+b+e+b))==1553
assert len(new.distinct_baseline_rows(b))==528
families=("vtm_yuv444","mbt2018","cheng2020-anchor")
caps=(.005,.0075,.010)
def physical(r):
    return (r["base_codec"],r["source"],r["reference_sha256"],r["bitstream_sha256"],r["sha256"])
a6_phys={physical(r) for r in b}
independent=[r for r in a if physical(r) not in a6_phys]+list(b)
assert len(independent)==1553
combined=new.budget_frontier_rows(new.settings_from_baseline_rows(a+b+e),caps,families)
original=old.budget_frontier_rows(old.settings_from_baseline_rows(oa+ob+oe),caps,families)
a6only=new.budget_frontier_rows(new.settings_from_baseline_rows(b),caps,families)
def oracle(rows,fig):
    groups=collections.defaultdict(list)
    for r in rows:
        groups[r["base_codec"],r["setting"]].append(r)
    for record in fig:
        options=[]
        for (codec,name),g in groups.items():
            if codec!=record["codec"] or max(float(r["bpp"]) for r in g)>record["budget"]: continue
            if len(g)!=24 or {r["source"] for r in g}!={f"kodim{i:02}" for i in range(1,25)}:continue
            options.append((name,g))
        setting,g=min(options,key=lambda item:(-fmean(float(r["dino_mix"]) for r in item[1]),fmean(float(r["bpp"]) for r in item[1]),item[0]))
        assert setting==record["setting"] and record["coverage_full"],(record,setting)
        for k,m in [("dino_mix_mean","dino_mix"),("lpips_mean","lpips_cpu"),("official_topiq_nr_mean","official_topiq_nr_cpu"),("liqe_mean","liqe_cpu"),("actual_bpp_mean","bpp")]:
            assert abs(record[k]-fmean(float(r[m]) for r in g))<1e-12,(record,k)
        record["eligible_full_settings"]=len(options)
oracle(independent,combined);oracle(b,a6only)
diff=[]
for o,n in zip(original,combined):
    diff.append(dict(codec=n["codec"],budget=n["budget"],before_setting=o["setting"],after_setting=n["setting"],before_eligible=o["eligible_settings"],
        after_eligible=n["eligible_settings"],before_family_settings=o["n_settings_total"],after_family_settings=n["n_settings_total"],dino_change=n["dino_mix_mean"]-o["dino_mix_mean"]))
print(json.dumps(dict(combined=combined,a6only=a6only,diff=diff,raw_rows=len(a+b+e),unique_rows=len(independent))))
