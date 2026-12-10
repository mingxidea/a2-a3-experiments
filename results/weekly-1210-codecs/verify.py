"""Verify the final report against its inputs, independent of the figure renderer."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
FAMILIES=("aeic","lalic","msillm","rdeic","tcm")
EXPECTED={"aeic":120,"lalic":144,"msillm":72,"rdeic":48,"tcm":120}


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    for entry in rows(OUT/"comparison-inputs.csv"):
        assert sha(ROOT/entry["file"])==entry["sha256"],entry
    n=0
    for family in FAMILIES:
        base=OUT/family
        scored=base/"unified-scores.csv"
        records=rows(scored)
        receipt=json.loads((base/"unified-receipt.json").read_bytes())
        assert receipt["output_sha256"]==sha(scored)
        assert {"dino","fr","lpips","ms_ssim"}.issubset(receipt["metrics"])
        assert len(records)==EXPECTED[family]
        assert len({(r["source"],r["setting"]) for r in records})==len(records)
        for r in records:
            assert all(math.isfinite(float(r[k])) for k in ("psnr_db","ssim","ms_ssim","dino_mix","lpips"))
        n+=len(records)
    rates=rows(OUT/"strict-budget.csv")
    for r in rates:
        if r["setting"]:
            assert int(r["n"])==24 and float(r["max_bpp"])<=float(r["budget"])
    packets=rows(OUT/"rate-control/per-image.csv")
    codes=json.loads((OUT/"rate-control/model-ids.json").read_bytes())
    for r in packets:
        path=ROOT/r["stream"]
        data=path.read_bytes()
        assert codes[r["codec"]][data[0]]==r["selected_setting"]
        assert len(data)==int(r["stream_bytes"])<=int(float(r["budget"])*393216/8)
        assert sha(path)==r["stream_sha256"] and hashlib.sha256(data[1:]).hexdigest()==r["inner_stream_sha256"]
    for name in ("README.md","tables.md"):
        for link in re.findall(r"\]\(([^)]+)\)",(OUT/name).read_text(encoding="utf-8")):
            if not link.startswith("https://"):
                assert (OUT/link).is_file(),(name,link)
    figures=("kodak01-reconstructions.png","kodak24-rate-quality.png","kodak24-rate-quality.pdf")
    receipt=dict(source_count=24,settings=n//24,scored_images=n,per_family=EXPECTED,
                 verified_rate_control_packets=len(packets),verified_source_paired_rows=len(rows(OUT/"near-rate-pairs.csv")),
                 budget_rows=len(rates),figures={k:sha(OUT/k) for k in figures})
    (OUT/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
