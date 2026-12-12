"""Verify the V2 dual-axis export and unchanged V1/V2 image and pair identities."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from build_omni import BASE, read, sha
from playwright.sync_api import sync_playwright
from verify import export_payload


def main():
    v1 = read(BASE / "omni_pairs_private.csv")
    v2 = read(BASE / "omni_v2_pairs_private.csv")
    assert len(v1) == len(v2) == 50 and v1[0]["audit_id"] != v2[0]["audit_id"]
    assert all({k:v for k,v in a.items() if k!="audit_id"} == {k:v for k,v in b.items() if k!="audit_id"}
               for a,b in zip(v1,v2))
    lock = json.loads((BASE / "omni-v2-panel-receipt.json").read_bytes())
    path = BASE / "Omni-离线盲评-v2.zip"
    assert sha(path.read_bytes()) == lock["public_zip_sha256"]
    with tempfile.TemporaryDirectory(prefix="omni-v2-software-fixture-") as tmp:
        directory = Path(tmp)
        with ZipFile(BASE / "Omni-离线盲评.zip") as old, ZipFile(path) as new:
            media = [entry for entry in old.namelist() if entry.startswith("media/")]
            assert media == [entry for entry in new.namelist() if entry.startswith("media/")]
            for entry in media:
                assert old.read(entry) == new.read(entry)
            new.extractall(directory)
        with sync_playwright() as play:
            browser = play.chromium.launch(executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
                                           headless=True)
            page = browser.new_page()
            page.context.route("http**",lambda route:route.abort())
            page.goto((directory/"index.html").as_uri()+"?test=1",wait_until="load")
            page.wait_for_function("Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)")
            assert page.locator("#goto option").count() == 50
            page.locator("#prefA").select_option("5")
            page.locator("#prefB").select_option("2")
            page.locator('[data-choice="A"]').click()
            page.locator("#record").click()
            assert "两组分数" in page.locator("#msg").inner_text()
            page.locator("#scoreA").select_option("2")
            page.locator("#scoreB").select_option("5")
            page.locator('[data-style-choice="B"]').click()
            page.locator("#record").click()
            page.reload()
            assert page.locator("#progress").inner_text()=="已答 1 / 50"
            page.locator("#goto").select_option("0")
            assert page.locator("#prefA").input_value()=="5" and page.locator("#scoreA").input_value()=="2"
            raw=export_payload(page)
            page.locator("#show").click()
            assert page.locator("#csvText").input_value().splitlines()==raw.splitlines()
            row = list(csv.DictReader(raw.splitlines()))[0]
            assert row["mode"]=="fixture" and row["audit_id"]==lock["audit_id"]
            assert row["choice"]=="A" and row["style_choice"]=="B"
            assert row["A_preference"]=="5" and row["A_score"]=="2"
            export = directory / "fixture-export.csv"
            export.write_bytes(raw.encode())
            browser.close()
        result = directory / "analysis-fixture.json"
        command=[sys.executable,"-B",str(BASE/"analyze.py"),"omni",str(export),"--output",str(result)]
        subprocess.run([*command,"--fixture"],check=True)
        actual=json.loads(result.read_bytes())
        assert actual["study"] == lock["audit_id"] and set(actual["axes"]) == {"personal_liking","target_style_matching"}
        p,s=(actual["axes"][k]["model_results"]["Style_TOPIQ_NR"]["agreement"]
             for k in ("personal_liking","target_style_matching"))
        assert p in (0.0,1.0) and s==1-p
        forbidden=subprocess.run(command, capture_output=True)
        assert forbidden.returncode != 0 and b"separate" in forbidden.stderr
    (BASE / "omni-v2-verification.json").write_text(json.dumps(dict(
        audit_id=lock["audit_id"], identical_pairs=50, byte_identical_pngs=len(media),
        offline_browser_loaded=True, independent_axes_and_reload=True, exact_blob_and_text_export=True,
        fixture_only=True, dual_axis_analyzer_validated=True, fixture_rejected_by_human_import=True,
        human_responses_created=0,
    ),indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
