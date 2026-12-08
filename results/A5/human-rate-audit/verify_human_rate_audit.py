"""Exercise offline UI and scoring with synthetic responses only."""
import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright
from analyze_human_rate_audit import analyze,read

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--browser',type=Path)
args=parser.parse_args()
base=Path(__file__).resolve().parent
key=read(base/'human_rate_audit_pairs_key.csv')
blind_path=base/'human_rate_audit_pairs_blind.json'
blind=json.loads(blind_path.read_text('utf-8'))
assert len(blind['pairs'])==len(key)==60
for k,p in zip(key,blind['pairs']):
    assert k['pair_id']==p['pair_id']
    for side,field in [('reference','reference_sha256'),('A','A_sha256'),('B','B_sha256')]:
        assert hashlib.sha256((base/p[side]).read_bytes()).hexdigest()==k[field]
for file in [blind_path,base/'human_rate_audit_app.html',base/'public/human_rate_audit_app.html']:
    assert not re.search(rb'bpp|R(?:015|020|035|055|080|120|160|220)|dino|nr_r03|fr_r03|conflict',file.read_bytes(),re.I)
with tempfile.TemporaryDirectory() as tmp,sync_playwright() as play:
    browser=play.chromium.launch(executable_path=str(args.browser) if args.browser else None,headless=True)
    for html in [base/'public/human_rate_audit_app.html',base/'human_rate_audit_app.html']:
        page=browser.new_page()
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(html.as_uri(),wait_until='load',timeout=150000)
        page.wait_for_function('Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)',timeout=30000)
        assert page.locator('#goto option').count()==60
        page.keyboard.press('ArrowLeft')
        page.keyboard.press('ArrowDown')
        page.keyboard.press('ArrowRight')
        assert page.locator('#progress').inner_text()=='已答 3 / 60'
        page.reload(timeout=150000)
        assert page.locator('#progress').inner_text()=='已答 3 / 60'
        page.locator('#goto').select_option('1')
        assert page.locator('[data-choice=tie]').get_attribute('aria-pressed')=='true'
        with page.expect_download() as dl:
            page.locator('#save').click()
        download=Path(tmp)/'sample.csv'
        dl.value.save_as(download)
        assert [r['choice'] for r in read(download)]==['A','tie','B']
        result=analyze(key,[download,download])
        assert result['unique_votes']==3 and result['groups']['all']['tie']==1
        assert result['logistic']['status']=='fitted'
        assert not errors,errors
        page.close()
    browser.close()
    # Gold synthetic fixture: all comparisons choose the higher measured rate.
    votes=[dict(audit_id=r['audit_id'],participant_id='test-fixture',pair_id=r['pair_id'],
             choice='A' if float(r['A_bpp'])>float(r['B_bpp']) else 'B') for r in key]
    fake=Path(tmp)/'fixture.csv'
    with fake.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(votes[0]));w.writeheader();w.writerows(votes)
    score=analyze(key,[fake])
    assert score['groups']['all']['high']==60 and score['groups']['all']['metrics']['bpp']['agreement']==1.0
    assert score['groups']['all']['metrics']['bpp']['pair_majority_binomial_p']==2**-59
receipt=dict(checked_public_media_sha256=True,blind_ui_tokens_absent=True,unique_pairs=60,styles=10,
             transitions=3,confirmed_higher_on_left=sum(float(k['A_bpp'])>float(k['B_bpp']) for k in key),
             conflict_pairs=sum(int(k['conflict']) for k in key),browser_bundles_passed=2,keyboard_and_reload=True,
             export_checked=True,analysis_gold_fixture_passed=True,human_votes_collected=0)
(base/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt))