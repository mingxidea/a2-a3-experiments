"""Select by byte count only, serialize the choice, and verify the recovered stream."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DEST = OUT/"rate-control"
CONFIGS = {
    "AEIC-SE": ["ft32","ft16","ft8","ft4","ft2"],
    "MS-ILLM": ["vlo1","vlo2","q1"],
    "LALIC": ["q1-bicubic-112","q1-bicubic-128","q1-bicubic-160","q1-bicubic-192","q1-native","q2-native"],
    "LIC-TCM": ["0.0025_s1-8","0.0025_s1-6","0.0025_s1-5","0.0025","0.0035"],
    "RDEIC": ["0.1-step2-half-bicubic","0.1-step2"],
}


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests",type=Path,nargs="+")
    args=parser.parse_args()
    grouped=defaultdict(lambda:defaultdict(dict))
    for p in args.manifests:
        with p.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                family,source,setting=r["codec"],r["source"],r["setting"]
                if family=="LIC-TCM-resampled":
                    family="LIC-TCM"
                if family in CONFIGS:
                    assert setting in CONFIGS[family] and setting not in grouped[family][source]
                    grouped[family][source][setting]=r
    assert grouped.keys()==CONFIGS.keys()
    audit=[]
    summaries=[]
    DEST.mkdir(exist_ok=True)
    (DEST/"model-ids.json").write_text(json.dumps(CONFIGS,indent=2),encoding="utf8")
    for family,sources in sorted(grouped.items()):
        assert set(sources)=={f"kodim{i:02}" for i in range(1,25)}
        for cap in (.015,.020):
            limit=int(cap*393216/8)
            selected=[]
            for source,options in sorted(sources.items()):
                assert set(options)==set(CONFIGS[family]),(family,source,sorted(options))
                eligible=[r for r in options.values() if int(r["stream_bytes"])+1<=limit]
                if not eligible:
                    continue
                r=max(eligible,key=lambda item:(int(item["stream_bytes"]),-CONFIGS[family].index(item["setting"])))
                payload=(ROOT/r["stream"]).read_bytes()
                index=CONFIGS[family].index(r["setting"])
                tag=f"R{round(cap*1000):03d}"
                path=DEST/"packets"/family/tag/(source+".bin")
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(bytes([index])+payload)
                received=path.read_bytes()
                assert CONFIGS[family][received[0]]==r["setting"]
                assert hashlib.sha256(received[1:]).hexdigest()==r["stream_sha256"]
                assert len(received)==int(r["stream_bytes"])+1<=limit
                row=dict(codec=family,budget=cap,source=source,selected_setting=r["setting"],
                         stream_bytes=len(received),bpp=len(received)*8/393216,
                         stream=path.relative_to(ROOT).as_posix(),stream_sha256=hashlib.sha256(received).hexdigest(),
                         inner_stream_sha256=r["stream_sha256"],verified_image_sha256=r["image_sha256"])
                for m in ("dino_mix","psnr_db","ssim","lpips"):
                    if r.get(m):
                        row[m]=float(r[m])
                selected.append(row)
            audit.extend(selected)
            counts=Counter(r["selected_setting"] for r in selected)
            summary=dict(codec=family,budget=cap,n=len(selected),byte_limit=limit,
                         max_bpp=max((r["bpp"] for r in selected),default=""),
                         within_5pct_of_cap=sum(cap/r["bpp"]<=1.05 for r in selected),
                         setting_counts=json.dumps(dict(sorted(counts.items()))))
            for metric in ("bpp","dino_mix","psnr_db","ssim","lpips"):
                if selected and all(metric in r for r in selected):
                    summary[metric]=sum(r[metric] for r in selected)/len(selected)
            summaries.append(summary)
    write(DEST/"per-image.csv",audit)
    write(DEST/"summary.csv",summaries)


if __name__=="__main__":
    main()
