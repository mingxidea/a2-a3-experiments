"""Independently audit Kodak codec files and strict, fixed-setting source coverage."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from PIL import Image

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--add", type=Path, nargs="*",default=[])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    history = args.workspace / "results/A2-codec-demo/baselines-resampled-kodak24"
    inputs = [(history/name, args.workspace) for name in ("measurements_native_kodak24_under_024.csv","measurements_resampled_kodak24.csv")]
    inputs += [(p,p.parent) for p in args.add]
    groups = defaultdict(list)
    audited = []
    checksums = {}
    def check(path,wanted):
        if path not in checksums:
            checksums[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksums[path] != wanted:
            raise ValueError(f"Unexpected SHA-256: {path}")
    for manifest,root in inputs:
        records = rows(manifest)
        for row in records:
            img = root / row["image"]
            stream = root / row["stream"]
            ref = args.workspace / row["reference"]
            for file,col in [(stream,"bitstream_sha256"),(img,"sha256"),(ref,"reference_sha256")]:
                check(file,row[col])
            with Image.open(img) as dec, Image.open(ref) as orig:
                if dec.size != orig.size or orig.width*orig.height != 393216:
                    raise ValueError(f"Resolution mismatch: {img}")
            nbytes = stream.stat().st_size
            bpp = 8*nbytes/393216
            if nbytes != int(row["bitstream_bytes"]) or abs(bpp-float(row["bpp"]))>1e-12:
                raise ValueError(f"Unexpected byte count: {stream}")
            setting = (row["base_codec"],row["setting"])
            groups[("extended",*setting)].append((row["source"],bpp))
            if root==args.workspace:
                groups[("historical",*setting)].append((row["source"],bpp))
        audited.append({"manifest":manifest.name,"rows":len(records),"sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()})
    coverage = []
    for cohort,codec in sorted(set((c,k) for c,k,s in groups)):
        for budget in [.015,.020,.035,.055,.080,.120,.160,.220]:
            pts = [(s,g) for (c,k,s),g in groups.items() if c==cohort and k==codec]
            counts = [(s,len({i for i,b in g if b<=budget})) for s,g in pts]
            best = max(n for s,n in counts)
            union = len({i for s,g in pts for i,b in g if b<=budget})
            coverage.append(dict(cohort=cohort,codec=codec,budget=budget,best_fixed_setting_sources=best,
                                 any_setting_sources=union,best_fixed_settings="|".join(s for s,n in counts if n==best),
                                 complete_fixed_settings=sum(n==24 for s,n in counts)))
    with (args.out / "codec_budget_coverage_audit.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(coverage[0])); w.writeheader(); w.writerows(coverage)
    receipt = dict(inputs=audited,files_sha256_verified=len(checksums),rows=sum(a["rows"] for a in audited),
                   original_pixels=393216,byte_count="complete stream on disk",resolution="decoded PNG size equals source size")
    (args.out / "codec_stream_audit.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(receipt)
if __name__=="__main__":
    main()

