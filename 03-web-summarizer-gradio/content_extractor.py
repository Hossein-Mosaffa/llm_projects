"""
content_extractor.py

Selenium-based web content extractor. Fetches a URL (including JS-rendered
SPAs like claude.ai share pages), waits for content to render, and returns
cleaned plain text suitable for passing to an LLM for summarization.

Import and use as a module:

    from content_extractor import extract_content

    result = extract_content("https://claude.ai/share/xxxxxxxx")
    if result["success"]:
        text_for_llm = result["text"]
    else:
        print("Failed:", result["error"])

Requirements:
    pip install selenium beautifulsoup4
    A local Chrome/Chromium installation (Selenium 4.6+ auto-downloads the
    matching chromedriver itself via "Selenium Manager" -- I believe this
    has been true since roughly Selenium 4.6, but worth confirming against
    your installed Selenium version if driver download fails).
"""

# =============================================================================
# Imports
# =============================================================================

import time
import logging
from typing import Optional, Dict

# Selenium: drives a real (headless) Chrome browser so JS-rendered pages
# (single-page apps, etc.) get a chance to fully load before we scrape them.
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException

# BeautifulSoup: used only for the "strip boilerplate tags + get visible
# text" step, after Selenium has already produced fully-rendered HTML.
from bs4 import BeautifulSoup

# -----------------------------------------------------------------------------
# Logging setup
# -----------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Configuration / constants
# -----------------------------------------------------------------------------

# Default browser User-Agent string sent with requests. Spoofing a normal
# desktop Chrome UA (rather than the default headless-Chrome UA string)
# helps avoid some basic bot-detection / "unsupported browser" pages.
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)


# =============================================================================
# Driver setup
# =============================================================================

def _build_driver(headless: bool = True, user_agent: Optional[str] = None) -> webdriver.Chrome:
    """Configure and return a Chrome webdriver instance."""
    options = Options()
    if headless:
        # "--headless=new" uses Chrome's newer headless mode, which renders
        # closer to a normal (non-headless) browser and tends to handle
        # modern JS-heavy SPAs more reliably than the legacy headless mode.
        options.add_argument("--headless=new")
    # Common flags for running Chrome in constrained/containerized
    # environments (CI runners, Docker, etc.) where sandboxing, a real
    # /dev/shm, or a GPU may not be available.
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    # Reduce obvious "this is an automated browser" signals so SPAs render normally
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    # Use the caller-supplied UA if given, otherwise fall back to the
    # spoofed desktop-Chrome UA defined above.
    options.add_argument(f"user-agent={user_agent or DEFAULT_USER_AGENT}")

    driver = webdriver.Chrome(options=options)
    try:
        # Belt-and-suspenders anti-detection: overwrite navigator.webdriver
        # (normally `true` in automated browsers) before any page script
        # runs, via a Chrome DevTools Protocol (CDP) command.
        driver.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument",
            {"source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"},
        )
    except WebDriverException:
        pass  # non-critical if CDP command isn't supported
    return driver


# =============================================================================
# HTML -> plain text cleaning
# =============================================================================

def _clean_html_to_text(html: str) -> Dict[str, str]:
    """Strip boilerplate/non-content tags and return {'title', 'text'}."""
    soup = BeautifulSoup(html, "html.parser")

    # Grab the page <title> before any elements get removed below.
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    # Remove tags that are almost never "content" an LLM would want:
    # scripts/styles (no visible text anyway), inline SVG markup, and
    # structural chrome like headers/footers/navs.
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
        tag.decompose()

    # Extract visible text, using newlines as separators so block-level
    # elements don't get smashed together into one run-on line.
    text = soup.get_text(separator="\n")

    # Collapse blank/whitespace-only lines so the output isn't full of
    # extra blank lines left over from the original HTML structure.
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    cleaned = "\n".join(lines)

    return {"title": title, "text": cleaned}


# =============================================================================
# Public API
# =============================================================================

def extract_content(
    url: str,
    wait_selector: Optional[str] = None,
    wait_timeout: int = 30,
    extra_wait: float = 2.0,
    headless: bool = True,
    max_chars: Optional[int] = None,
) -> Dict[str, str]:
    """
    Extract visible text content from a (possibly JS-rendered) web page.

    Args:
        url: Page to fetch.
        wait_selector: CSS selector to explicitly wait for before scraping
            (e.g. "main" or a chat-container class). Use this if the default
            "wait for <body>, then sleep" isn't reliable for a given site.
        wait_timeout: Max seconds to wait for the selector / body to appear.
        extra_wait: Extra seconds to sleep after load, letting async JS
            (typical for SPAs) finish populating the DOM.
        headless: Run Chrome headless. Set False if you need to visually
            debug why a page isn't rendering as expected.
        max_chars: Optionally truncate output text to this length (useful
            for staying under an LLM's context window).

    Returns:
        dict: {"url", "title", "text", "success", "error"}
    """
    # Default result shape returned on every code path (success or
    # failure), so callers can always safely check result["success"] /
    # result["error"] without needing a try/except of their own.
    result = {"url": url, "title": "", "text": "", "success": False, "error": None}
    driver = None
    try:
        driver = _build_driver(headless=headless)
        # Give the page load itself extra headroom beyond wait_timeout,
        # since wait_timeout is really meant for the *post-load* element wait.
        driver.set_page_load_timeout(wait_timeout + 20)
        driver.get(url)

        wait = WebDriverWait(driver, wait_timeout)
        try:
            if wait_selector:
                # Caller told us specifically what element signals "ready".
                wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, wait_selector)))
            else:
                # Fallback: just wait for <body> to exist. Good enough for
                # simple pages, but SPAs may still be populating content
                # after <body> appears -- hence extra_wait below.
                wait.until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        except TimeoutException:
            # Don't hard-fail on a timeout -- scrape whatever DOM state we
            # have rather than returning nothing.
            logger.warning("Timed out waiting for selector; extracting whatever loaded so far.")

        if extra_wait > 0:
            # Extra buffer for async JS (data fetches, hydration, etc.) to
            # finish rendering content after the wait_selector/body check passes.
            time.sleep(extra_wait)

        html = driver.page_source
        parsed = _clean_html_to_text(html)

        text = parsed["text"]
        if max_chars and len(text) > max_chars:
            # Hard truncate + marker, rather than raising, so callers get a
            # usable (if partial) result instead of an error.
            text = text[:max_chars] + "\n...[truncated]"

        result.update({"title": parsed["title"], "text": text, "success": True})

    except WebDriverException as e:
        # Covers browser/driver-level failures: driver crashed, page load
        # timed out, network errors, etc.
        logger.error(f"WebDriver error fetching {url}: {e}")
        result["error"] = str(e)
    except Exception as e:
        # Catch-all so a single bad URL/page never raises out of this
        # function -- callers can rely on always getting a result dict back.
        logger.error(f"Unexpected error fetching {url}: {e}")
        result["error"] = str(e)
    finally:
        # Always clean up the browser process/session, even on failure,
        # to avoid leaking Chrome processes.
        if driver:
            driver.quit()

    return result


# =============================================================================
# CLI entry point
# =============================================================================
# Lets you run this file directly for a quick manual test, e.g.:
#     python content_extractor.py https://example.com
# and see the resulting {"url", "title", "text", "success", "error"} dict
# pretty-printed as JSON. Falls back to https://example.com if no URL is
# passed as a command-line argument.

if __name__ == "__main__":
    import sys
    import json

    test_url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    output = extract_content(test_url)
    print(json.dumps(output, indent=2, ensure_ascii=False))
