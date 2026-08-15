from playwright.sync_api import sync_playwright

url = "https://academicpositions.com/find-jobs?page=1"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()
    page.goto(url, wait_until="domcontentloaded")
    page.pause()
    browser.close()
