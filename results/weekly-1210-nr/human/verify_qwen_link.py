"""Exercise missing, invalid, and true ties using temporary fixtures only."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from analyze import run
from build_omni import BASE, csv_text, read
from link_qwen import KODAK_KEY, build


with tempfile.TemporaryDirectory(prefix="qwen-supplement-fixture-") as tmp:
    d = Path(tmp)
    key = read(BASE / "omni_pairs_private.csv")
    # The same SHA can receive different grades under different target styles.
    a, b, c = key[:3]
    plans = ((a, 8, 8), (b, 3, 8), (c, True, None))
    multi, single = d / "multi.jsonl", d / "single.jsonl"
    records = [dict(image_sha256=row[f"{side}_sha256"], variant="original_order",
                    style_order=[row["style"]], ratings={row["style"]:val})
               for row,x,y in plans for side,val in (("A",x),("B",y))]
    multi.write_text("\n".join(json.dumps(r) for r in records),encoding="utf-8")
    single.write_text("\n".join(json.dumps(dict(image_sha256=r["image_sha256"], style=r["style_order"][0],
                                               rating=next(iter(r["ratings"].values())))) for r in records),encoding="utf-8")
    kodak = d / "kodak.csv"
    first = read(KODAK_KEY)[0]
    kodak.write_bytes(csv_text([dict(pair_id=first["pair_id"], style=first["style"],
                                    A_sha256=first["B_sha256"], B_sha256=first["A_sha256"],
                                    A_qwen=2,B_qwen=9,qwen_winner="B")]).encode())
    report = build(SimpleNamespace(output=d,fixture=True,omni=multi,single=single,kodak=kodak))
    rows = read(d / "omni_qwen_multi_supplement.csv")
    by_pair = {r["pair_id"]:r for r in rows}
    assert by_pair[a["pair_id"]]["prediction"] == "tie" and by_pair[a["pair_id"]]["status"] == "ok"
    assert by_pair[b["pair_id"]]["prediction"] == "B" and by_pair[b["pair_id"]]["status"] == "ok"
    assert not by_pair[c["pair_id"]]["prediction"] and by_pair[c["pair_id"]]["status"] == "invalid"
    assert read(d / "kodak_qwen_kodak_supplement.csv")[0]["prediction"] == "A"
    export = d / "fixture-export.csv"
    export.write_bytes(csv_text([dict(audit_id=r["audit_id"], participant_id="fixture-qwen", pair_id=r["pair_id"],
                                     choice="B", A_score=3, B_score=4, mode="fixture") for r in key[:4]]).encode())
    output = run(key, rows, [export], omni=True, fixture=True)
    checked = output["model_results"]["Official_Qwen3VL2B_multi_style"]
    assert checked["decisive_human_votes"] == 4 and checked["comparable_votes"] == 1
    assert checked["decisive_votes_without_valid_model_score"] == 2 and checked["decisive_votes_with_model_tie"] == 1
    assert checked["agreement"] == 1
    assert report["input_class"] == "software_fixture"
print("Fixture verified: genuine tie, invalid, missing, SHA-based side reversal, and 2AFC denominators.")
