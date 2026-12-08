"""Run an isolated offline browser smoke test. All choices are synthetic and discarded."""
import argparse
import csv
import json
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--browser",required=True)
    ap.add_argument("--folder",type=Path,default=Path(__file__).resolve().parent/"human-rate-audit")
    args=ap.parse_args()
    page_path=args.folder/"human_rate_audit_app.html"
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.browser,headless=True)
        context=browser.new_context(offline=True,accept_downloads=True)
        page=context.new_page()
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(page_path.as_uri())
        def ready():
            page.wait_for_function("Array.from(document.querySelectorAll('main img')).every(x=>x.complete&&x.naturalWidth>0)")
        ready()
        assert page.locator("#goto option").count()==60
        # Verify all 180 display slots at the file:// normal entry point, including reused references.
        for i in range(60):
            page.locator("#goto").select_option(str(i))
            ready()
        page.locator("#goto").select_option("0")
        page.locator("h1").click()
        for key in ("ArrowLeft","ArrowRight","ArrowDown"):
            page.keyboard.press(key)
        assert page.locator("#progress").inner_text()=="已答 3 / 60"
        page.reload()
        ready()
        assert page.locator("#progress").inner_text()=="已答 3 / 60"
        with page.expect_download() as download:
            page.locator("#save").click()
        output=Path(tmp)/"responses.csv"
        download.value.save_as(output)
        with output.open(encoding="utf-8-sig",newline="") as f:
            votes=list(csv.DictReader(f))
        assert [r["choice"] for r in votes]==["A","B","tie"]
        assert not errors
        receipt=dict(browser=browser.version,offline=True,public_comparisons=60,image_slots_loaded=180,synthetic_actions=3,
                     reload_persists=True,export_choices=["A","B","tie"],page_errors=errors,real_human_responses=0)
        context.close()
        browser.close()
    (args.folder/"browser_smoke_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

