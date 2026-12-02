from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True,timeout=15000)
    page=browser.new_page()
    page.goto((Path('results/A2-codec-demo/index.html').resolve()).as_uri(),timeout=20000)
    for task,count in [('photo',528),('edition',9)]:
        page.select_option('#task',task)
        assert page.locator('#sample option').count()==count
        page.select_option('#sample','kodim23 / Pixel')
        for budget in ('first_use','installed'):
            page.select_option('#budget',budget)
            page.wait_for_function('document.querySelectorAll("article img").length === 4 && Array.from(document.querySelectorAll("article img")).every(i=>i.complete && i.naturalWidth>0)')
        print(task,count,'both budgets rendered')
    browser.close()
