"""Audit the 360 COCO receiver ballots against pinned train/dev and a digest-only source exclusion list.

--asset-root is repeatable. --reference-root and --decoded-root also accept flat historic directories.
Only explicitly named files are checked. If --fetch-references is supplied, fetch the 12 indexed JPGs
into that directory, checking bytes and SHA before replacement. Pixel files are never bundled.
"""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
META="results/style-modeling-data"
FILES={
    "ratings":("ratings/receiver-fit-coco.csv","8b9ad41c3396bf5f961efd82d24af7f81c4d08f0c5d9a508cae017710a789171"),
    "assets":("dataset/training/receiver-coco-assets.csv","24c8974ee4d37e6e60292f56fa39b835eaca305f5e3134b91b5a9010e0fa7f62"),
    "references":("dataset/training/receiver-coco-reference-index.csv","c66b4bb515b010c95996ba4163334b39ed07ab0622f1c4e1d22fe161e3ec7736"),
}
OMNI_SHA="a055b77732363a302dd59942ffc46dc33814d4228dc80cf56487f1e60e9f4403"
EXCLUSION_SHA="bd3ae806c9b8052356b1821488858fa84e6f3996bd49da498fe10d8929cd869b"


def digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def checked(path,pin):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin:raise ValueError(f"Unexpected metadata: {path}")
    return raw


def table(path,pin):
    return list(csv.DictReader(io.StringIO(checked(path,pin).decode("utf-8-sig"),newline=""),strict=True))


def atomic(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        temp=Path(stream.name)
        try:
            stream.write(text);stream.close();temp.replace(path)
        finally:temp.unlink(missing_ok=True)


def find(row,roots,flat,by_sha):
    path=Path(row["path"]);sha=row["sha256"]
    if path.is_absolute() or ".." in path.parts:raise ValueError("Invalid path in pinned roster")
    candidates=[p/path for p in roots]+[p/path.name for p in flat]+[p/(sha+path.suffix) for p in flat]
    if sha in by_sha:candidates.append(by_sha[sha])
    for candidate in candidates:
        if candidate.is_file():
            if candidate.stat().st_size!=int(row["bytes"]) or digest(candidate)!=sha:
                raise ValueError(f"Different bytes at history path {candidate}")
            by_sha[sha]=candidate.resolve();return by_sha[sha]
    return None


def fetch(row,root):
    filename=Path(row["path"]).name
    if row["url"]!="https://images.cocodataset.org/val2017/"+filename:
        raise ValueError("Unexpected reference URL")
    path=root/filename
    if not path.exists():
        # Both URLs address the COCO public bucket. The dotted virtual-host name
        # can fail TLS hostname verification while the S3 path-style endpoint works.
        try:
            response=urlopen(row["url"],timeout=15)
        except URLError:
            response=urlopen("https://s3.amazonaws.com/images.cocodataset.org/val2017/"+filename,timeout=25)
        with response:
            raw=response.read(int(row["bytes"])+1)
        if len(raw)!=int(row["bytes"]) or hashlib.sha256(raw).hexdigest()!=row["sha256"]:
            raise ValueError(f"Source identity check failed: {filename}")
        atomic(path,raw)
    return path


def inspect(args):
    root=args.repo/META
    labels,assets,refs=[table(root/rel,pin) for rel,pin in FILES.values()]
    omni=json.loads(checked(args.manifest,OMNI_SHA))
    exclude=json.loads(checked(args.source_exclusion,EXCLUSION_SHA))
    if set(omni["splits"])!={"train","dev"} or set(exclude)!={f"kodim{i:02}" for i in range(1,25)}:
        raise ValueError("Unexpected isolation roster")
    excluded=set(exclude.values())
    sources={r["source"]:r for r in refs}
    rows={r["path"]:r for r in assets}
    unique={r["sha256"] for r in labels}
    if (len(labels)!=360 or len(sources)!=12 or len(rows)!=260 or len(unique)!=232 or
            {r["sha256"] for r in assets}!=unique or len({r["sha256"] for r in refs})!=12):
        raise ValueError("Unexpected COCO receiver inventory")
    if (len({(r["source"],r["style_id"],r["role"]) for r in labels})!=360 or
            set(r["reviewer"] for r in labels)!={"simulated"} or set(r["use"] for r in labels)!={"receiver_fit"} or
            {r["split"] for r in labels}!={"train"} or {r["role"] for r in labels}!={"neutral","styled","decoy"}):
        raise ValueError("Unexpected COCO ballot structure")
    all_co=unique|{r["sha256"] for r in refs}
    intersections={}
    for name,rr in omni["splits"].items():
        overlap=all_co & {r[k] for r in rr for k in ("target_sha256","reference_sha256")}
        intersections["omni_"+name]=sorted(overlap)
    intersections["excluded_reference_sources"]=sorted(all_co & excluded)
    if any(intersections.values()):raise ValueError("COCO pictures overlap a protected source manifest")
    expected={(s,style,role) for s in sources for style in {r["style_id"] for r in labels} for role in ("styled","neutral","decoy")}
    if expected!={(r["source"],r["style_id"],r["role"]) for r in labels}:
        raise ValueError("Incomplete paired source/style panels")
    for r in labels:
        if ((r["source"],r["image"],r["sha256"],r["reference_sha256"]) !=
                (rows[r["image"]]["source"],rows[r["image"]]["path"],rows[r["image"]]["sha256"],sources[r["source"]]["sha256"]) or
                r["reference"]!=sources[r["source"]]["path"]):
            raise ValueError("Ballot source or pixel identity mismatch")
    if args.fetch_references:
        for r in refs: fetch(r,args.fetch_references)
    lookup={}
    reference_flat=list(args.reference_root)+([args.fetch_references] if args.fetch_references else [])
    for r in refs:find(r,args.asset_root,reference_flat,lookup)
    for r in assets:find(r,args.asset_root,args.decoded_root,lookup)
    candidates=[{**r,"image_resolved":str(lookup.get(r["sha256"],"")),"reference_resolved":str(lookup.get(r["reference_sha256"],""))}
                for r in labels]
    # Aliases of verified identical pixel files may cover further ballot paths.
    rr=Counter(r["content"] for r in labels);by_pixel=defaultdict(set)
    for r in labels:by_pixel[(r["source"],r["sha256"])].add(r["content"])
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    public=[{k:r[k] for k in ("source","style_id","role","image","sha256","reference","reference_sha256",
                               "content","label","reviewer","packet_sha256")} |
            {"target_bytes_verified":int(bool(r["image_resolved"])),"reference_bytes_verified":int(bool(r["reference_resolved"]))}
            for r in candidates]
    data=io.StringIO(newline="");writer=csv.DictWriter(data,fieldnames=tuple(public[0]));writer.writeheader();writer.writerows(public)
    roster=output/"coco360_inventory.csv";atomic(roster,data.getvalue().encode())
    available=sum(bool(r["image_resolved"] and r["reference_resolved"]) for r in candidates)
    diagnostics={"schema":"r03-coco-receiver-audit-1","reviewer":"simulated","n_ballots":len(labels),
            "n_source_groups":len(refs),"n_requested_target_styles":len({r["style_id"] for r in labels}),
            "content_grade_counts":dict(rr),"unique_target_paths":len(rows),"unique_target_sha256":len(unique),
            "pixel_groups_with_disagreeing_content_grade":sum(len(v)>1 for v in by_pixel.values()),
            "unique_target_images_available":len(unique & lookup.keys()),"unique_references_available":sum(r["sha256"] in lookup for r in refs),
            "verified_ballot_pairs":available,"eligible_for_receiver_eval":available==360,
            "per_source":[dict(source=k,n=sum(r["source"]==k for r in labels),grade_M=sum(r["source"]==k and r["content"]=="M" for r in labels),
                        usable_pairs=sum(r["source"]==k and bool(r["image_resolved"] and r["reference_resolved"]) for r in candidates))
                         for k in sorted(sources)],"disjoint_exact_sha256":intersections,
            "isolation_scope":"COCO target and reference file bytes vs Omni train/dev target and reference digests, and 24 excluded reference digests. No excluded outcomes opened.",
            "metadata_sha256":{k:v[1] for k,v in FILES.items()},"manifest_sha256":OMNI_SHA,
            "excluded_source_list_sha256":EXCLUSION_SHA,"inventory_csv_sha256":digest(roster),
            "script_sha256":digest(Path(__file__)),"input_artifact_kind":"actual decoded targets plus original source required"}
    if args.search_receipt:
        historical=json.loads(args.search_receipt.read_bytes())
        if (historical["expected_unique_sha256"]!=len(unique) or historical["expected_paths"]!=len(rows)
            or historical["archive_errors"] or historical["recovered_count"]!=len(historical["recovered_sha256_to_locations"])):
            raise ValueError("Incomplete historical delivery scan")
        diagnostics["historical_delivery_search"]={"sha256":digest(args.search_receipt),
            "retirement_index_files":historical["retirement_index_files"],"retirement_index_matches":len(historical["retirement_index_matches"]),
            **historical["search_counts"],"recovered_unique_target_sha256":historical["recovered_count"]}
    diagnostics.update(status="ready_for_receiver_evaluation" if available==360 else "r03_receiver_calibration_unverified",
                       r03_receiver_fitted=False,r03_receiver_evaluated=False)
    atomic(output/"coco360_audit.json",(json.dumps(diagnostics,indent=2,ensure_ascii=False)+"\n").encode())
    print(f"Verified {available}/360 pixel pairs, {diagnostics['unique_target_images_available']}/232 unique decoded targets, "
          f"{diagnostics['unique_references_available']}/12 source images. Exact disjointness checks passed.",flush=True)
    return diagnostics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("repo","source-exclusion","output"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"train_dev.json")
    for n in ("asset-root","reference-root","decoded-root"):p.add_argument("--"+n,type=Path,action="append",default=[])
    p.add_argument("--fetch-references",type=Path)
    p.add_argument("--search-receipt",type=Path,help="Historical cloud-storage delivery search receipt")
    inspect(p.parse_args())
