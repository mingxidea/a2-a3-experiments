"""Verify blind assets, offline browser export, and synthetic-only analysis paths."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from analyze import correlations, run
from build_omni import BASE, ROOT, csv_text, read
from playwright.sync_api import sync_playwright


def export_payload(page):
    # Read the exact browser-created blob in memory. The managed Chrome runner
    # cancels disk downloads, so the UI also offers a plain-text export route.
    page.evaluate("""() => {
        const make = URL.createObjectURL.bind(URL);
        URL.createObjectURL = blob => {window.auditCsv = blob.text(); return make(blob);};
        const click = HTMLAnchorElement.prototype.click;
        HTMLAnchorElement.prototype.click = function(){if(!this.download)click.call(this)};
    }""")
    page.locator("#save").click()
    return page.evaluate("window.auditCsv")


def browser_test(root, chrome):
    with sync_playwright() as play:
        downloads = root / "downloads"
        downloads.mkdir()
        browser = play.chromium.launch(executable_path=str(chrome), headless=True, downloads_path=str(downloads))
        page = browser.new_page(accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.context.route("http**", lambda route: route.abort())
        page.goto((root / "index.html").as_uri()+"?test=1", wait_until="load")
        assert page.locator("#goto option").count() == 50
        page.wait_for_function("Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)")
        page.locator("#record").click()
        assert "请填写" in page.locator("#msg").inner_text()
        page.locator("#scoreA").select_option("4")
        page.locator("#scoreB").select_option("4")
        page.locator('[data-choice="B"]').click()
        page.locator("#record").click()
        page.reload()
        assert page.locator("#progress").inner_text() == "已答 1 / 50"
        payload = export_payload(page)
        assert list(csv.DictReader(payload.splitlines()))[0]["mode"] == "fixture"
        page.locator("#show").click()
        assert page.locator("#csvText").input_value().splitlines() == payload.splitlines()
        assert not errors

        kodak = ROOT / "results/A5/human-rate-audit/public/human_rate_audit_app.html"
        page = browser.new_page(accept_downloads=True)
        page.context.route("http**", lambda route: route.abort())
        page.goto(kodak.as_uri(), wait_until="load")
        page.wait_for_function("Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)")
        assert page.locator("#goto option").count() == 60
        page.keyboard.press("ArrowLeft")
        page.keyboard.press("ArrowDown")
        page.reload()
        assert [r["choice"] for r in csv.DictReader(export_payload(page).splitlines())] == ["A","tie"]
        browser.close()


def main():
    kodi = ROOT / "results/A5/human-rate-audit"
    a = read(kodi / "human_rate_audit_pairs_key.csv")
    public = json.loads((kodi / "human_rate_audit_pairs_blind.json").read_bytes())
    assert len(a) == len(public["pairs"]) == 60
    for key, p in zip(a, public["pairs"]):
        assert key["pair_id"] == p["pair_id"]
        for side, digest in (("A","A_sha256"),("B","B_sha256"),("reference","reference_sha256")):
            assert hashlib.sha256((kodi / p[side]).read_bytes()).hexdigest() == key[digest]
    k = read(BASE / "omni_pairs_private.csv")
    omni_model = read(BASE / "omni_predictions.csv")
    with tempfile.TemporaryDirectory(prefix="human-audit-fixture-") as temp:
        root = Path(temp)
        with ZipFile(BASE / "Omni-离线盲评.zip") as archive:
            archive.extractall(root)
        html = (root / "index.html").read_text(encoding="utf-8")
        payload = json.loads(html.split("const data=",1)[1].split(",items=data.pairs",1)[0])
        assert all(set(r) == {"pair_id","style","A","B"} for r in payload["pairs"])
        by_pair = {r["pair_id"]:r for r in k}
        for p in payload["pairs"]:
            for side in ("A","B"):
                assert hashlib.sha256((root / p[side]).read_bytes()).hexdigest() == by_pair[p["pair_id"]][f"{side}_sha256"]
        browser_test(root, Path("C:/Program Files/Google/Chrome/Application/chrome.exe"))
        rows = []
        for reviewer in range(3):
            for i,p in enumerate(k):
                score_a, score_b = (i%5)+1, (i+reviewer+1)%5+1
                rows.append(dict(audit_id=p["audit_id"], participant_id=f"fixture-{reviewer}", pair_id=p["pair_id"],
                                 choice="A" if score_a>score_b else "B",A_score=score_a,B_score=score_b,mode="fixture"))
        f = root / "generated-test-only.csv"
        f.write_bytes(csv_text(rows).encode())
        outcome = run(k, omni_model, [f,f], omni=True, fixture=True)
        assert outcome["participants"] == 3 and outcome["total_responses"] == 150
        assert outcome["primary_votes"] == 120 and len(outcome["within_rater_hidden_retest"]) == 3
        assert outcome["interrater"]["fleiss"]["pairs"] == 40 and len(outcome["model_results"]) == 5
        assert outcome["interrater"]["style_grade_ICC_2_k_absolute"]["complete_images_by_style"] > 0
        try:
            run(k, omni_model, [f], omni=True, fixture=False)
        except ValueError as err:
            assert "separate" in str(err)
        else:
            raise AssertionError("Fixture entered real import")
        f2 = root / "kodak-generated-test-only.csv"
        fixtures = [dict(audit_id=p["audit_id"],participant_id="fixture-0",pair_id=p["pair_id"],
                         choice="A" if float(p["A_bpp"])>float(p["B_bpp"]) else "B") for p in a]
        f2.write_bytes(csv_text(fixtures).encode())
        models = [dict(pair_id=p["pair_id"],model="bpp",A=p["A_bpp"],B=p["B_bpp"],
                       prediction=row["choice"]) for p,row in zip(a,fixtures)]
        kodak_outcome = run(a, models, [f2,f2], omni=False, fixture=True)
        assert kodak_outcome["primary_votes"] == 60 and kodak_outcome["model_results"]["bpp"]["agreement"] == 1
        actual_kodak_models = read(BASE.parent / "kodak/blind60_predictions.csv")
        joined = run(a, actual_kodak_models, [f2], omni=False, fixture=True)
        assert len(actual_kodak_models) == 480 and len(joined["model_results"]) == 8
    old = ROOT / "results/omni22/human-review-20261120/2521f3b1baa3"
    raw = read(old / "ratings-original.csv")
    historical = read(old / "preferences.csv")
    data = {r["task_id"]:float(r["score"]) for r in raw if r["reviewer_type"]=="human" and r["kind"]=="preference"}
    assert len(historical)==79 and all(float(r["human_score"])==data[r["task_id"]] for r in historical)
    history = {m:correlations([float(r[m]) for r in historical],[float(r["human_score"]) for r in historical])
               for m in ("topiq","original_simulated_score","frozen_train_median","frozen_author_median")}
    receipt = dict(omni_primary_pairs=40, omni_hidden_repeats=10, kodak_pairs=60, browser_offline_passed=True,
                   browser_generated_blob_checked=True, omni_text_export_checked=True,
                   browser_disk_download_verified=False,
                   human_responses_created=0, test_csvs_temporary_and_removed=True, fixture_guard_passed=True,
                   duplicate_import_idempotent=True, actual_kodak_prediction_rows_joined=480,
                   historical_omni_legacy_correlations=history)
    (BASE / "verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
