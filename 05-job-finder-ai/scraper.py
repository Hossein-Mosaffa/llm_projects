"""Public-listing collector for the Job Finder Gradio app.

Review each source's terms of use and robots policy before deployment.
Do not bypass login, CAPTCHA, or anti-bot controls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Iterable
from urllib.parse import urljoin

from playwright.sync_api import Locator, Page, TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError


SOURCES: dict[str, str] = {
    "AcademicPositions": "https://academicpositions.com/find-jobs?page=1",
    "FindAPhD": "https://www.findaphd.com/phds/engineering/?10M7o0",
    "Erasmus Mundus": "https://www.eacea.ec.europa.eu/scholarships/erasmus-mundus-catalogue_en",
    "Nature Careers": "https://www.nature.com/naturecareers/jobs/",
}


CARD_SELECTORS = {
    "AcademicPositions": (
    "article:has(a.hover-title-underline), "
    ".card:has(a.hover-title-underline), "
    ".card-body:has(a.hover-title-underline)"
),
    "FindAPhD": ".phd-result-row-standard, .resultsRow",
    "Erasmus Mundus": ".ecl-card__body",
    "Nature Careers": "li.lister__item",
}

@dataclass(slots=True)
class Listing:
    source: str
    title: str
    url: str
    organization: str = ""
    department: str = ""
    location: str = ""
    description: str = ""
    deadline: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(value: str | None) -> str:
    return " ".join((value or "").split())


def safe_text(root: Locator, selector: str) -> str:
    """Return text or an empty string when an optional selector is missing."""
    try:
        locator = root.locator(selector).first
        if locator.count() == 0:
            return ""
        return clean_text(locator.inner_text(timeout=3_000))
    except PlaywrightTimeoutError:
        return ""


def safe_href(root: Locator, selector: str, base_url: str) -> str:
    """Return an absolute URL or an empty string when a link is unavailable."""
    try:
        locator = root.locator(selector).first
        if locator.count() == 0:
            return ""
        href = locator.get_attribute("href", timeout=3_000)
        return urljoin(base_url, href) if href else ""
    except PlaywrightTimeoutError:
        return ""


def limit_and_dedupe(items: list[Listing], max_items: int) -> list[Listing]:
    unique: dict[str, Listing] = {}
    for item in items:
        if item.title and item.url:
            unique.setdefault(item.url, item)
    return list(unique.values())[:max_items]


def extract_academicpositions(page: Page, max_items: int) -> list[Listing]:
    base_url = SOURCES["AcademicPositions"]

    # Use several possible containers; keep .card-body as a fallback.
    cards = page.locator(
        "article:has(a.hover-title-underline), "
        ".card:has(a.hover-title-underline), "
        ".card-body:has(a.hover-title-underline)"
    ).all()

    print(f"[AcademicPositions] candidate cards: {len(cards)}")

    results: list[Listing] = []

    for card in cards:
        title_link = card.locator("a.hover-title-underline").first

        title = safe_text(title_link, "h4") or safe_text(card, "a.hover-title-underline")
        href = safe_href(card, "a.hover-title-underline", base_url)

        # Skip non-listing cards / malformed entries.
        if not title or not href:
            continue

        results.append(
            Listing(
                source="AcademicPositions",
                title=title,
                url=href,
                organization=safe_text(card, "a.job-link"),
                location=safe_text(card, ".job-locations"),
                description=safe_text(card, "p.text-muted"),
                deadline=safe_text(card, "div.col-auto:has(i.fe-watch)"),
            )
        )

    results = limit_and_dedupe(results, max_items)
    print(f"[AcademicPositions] usable listings: {len(results)}")

    return results

def extract_findaphd(page: Page, max_items: int) -> list[Listing]:
    base_url = SOURCES["FindAPhD"]
    cards = page.locator(".phd-result-row-standard, .resultsRow").all()
    results: list[Listing] = []

    for card in cards:
        title = (
            safe_text(card, "h3 span.h4")
            or safe_text(card, "h3 a")
            or safe_text(card, "a.card h3")
        )

        href = (
            safe_href(card, "a.card", base_url)
            or safe_href(card, "h3 a", base_url)
            or safe_href(card, "a[href*='PhD-Projects']", base_url)
        )
        if not href:
            href = safe_href(card, "h3 a", base_url)

        results.append(
            Listing(
                source="FindAPhD",
                title=title,
                url=href,
                organization=safe_text(card, ".phd-result__dept-inst--inst"),
                department=safe_text(card, ".phd-result__dept-inst--dept"),
                description=safe_text(card, ".phd-result__description .descFrag"),
                deadline=safe_text(card, ".phd-icon-area .fa-calendar >> xpath=.."),
            )
        )

    return limit_and_dedupe(results, max_items)


def extract_erasmus_mundus(page: Page, max_items: int) -> list[Listing]:
    base_url = SOURCES["Erasmus Mundus"]
    cards = page.locator(".ecl-card__body").all()
    results: list[Listing] = []

    for card in cards:
        title = safe_text(card, "a.ecl-link .ecl-link__label")
        href = safe_href(card, "a.ecl-link", base_url)

        results.append(
            Listing(
                source="Erasmus Mundus",
                title=title,
                url=href,
                description=safe_text(card, ".ecl-content-block__description"),
            )
        )

    return limit_and_dedupe(results, max_items)


def extract_nature_careers(page: Page, max_items: int) -> list[Listing]:
    base_url = SOURCES["Nature Careers"]
    cards = page.locator("li.lister__item").all()
    results: list[Listing] = []

    for card in cards:
        title = safe_text(card, "h3.lister__header a")
        href = safe_href(card, "h3.lister__header a", base_url)

        results.append(
            Listing(
                source="Nature Careers",
                title=title,
                url=href,
                organization=safe_text(card, ".lister__meta-item--recruiter"),
                location=safe_text(card, ".lister__meta-item--location"),
                description=safe_text(card, "p.lister__description"),
            )
        )

    return limit_and_dedupe(results, max_items)


EXTRACTORS: dict[str, Callable[[Page, int], list[Listing]]] = {
    "AcademicPositions": extract_academicpositions,
    "FindAPhD": extract_findaphd,
    "Erasmus Mundus": extract_erasmus_mundus,
    "Nature Careers": extract_nature_careers,
}


def collect_source(
    source: str,
    max_items: int = 20,
    headless: bool = True,
) -> list[Listing]:
    if source not in SOURCES:
        raise ValueError(f"Unsupported source: {source}")

    url = SOURCES[source]
    card_selector = CARD_SELECTORS[source]

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=headless,
            slow_mo=150 if not headless else 0,
        )

        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            ),
            locale="en-US",
            viewport={"width": 1440, "height": 1000},
        )

        page = context.new_page()
        page.set_default_timeout(15_000)

        try:
            response = page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=60_000,
            )

            print(f"[{source}] HTTP status: {response.status if response else 'unknown'}")
            print(f"[{source}] Final URL: {page.url}")

            try:
                page.locator(card_selector).first.wait_for(
                    state="visible",
                    timeout=20_000,
                )
            except PlaywrightTimeoutError:
                print(f"[{source}] No cards found for selector: {card_selector}")
                print(f"[{source}] Page title: {page.title()}")
                print(f"[{source}] Card count: {page.locator(card_selector).count()}")

                debug_path = f"debug_{source.lower().replace(' ', '_')}.png"
                page.screenshot(path=debug_path, full_page=True)
                html_path = f"debug_{source.lower().replace(' ', '_')}.html"
                with open(html_path, "w", encoding="utf-8") as file:
                    file.write(page.content())

                print(f"[{source}] HTML saved: {html_path}")
                print(f"[{source}] Screenshot saved: {debug_path}")

                return []

            page.wait_for_timeout(1_000)

            count = page.locator(card_selector).count()
            print(f"[{source}] Found {count} listing cards.")

            return EXTRACTORS[source](page, max_items)

        finally:
            context.close()
            browser.close()

def collect_sources(
    selected_sources: Iterable[str],
    max_items: int = 20,
    headless: bool = True,
) -> list[dict]:
    results = []

    for source in selected_sources:
        try:
            source_results = collect_source(
                source,
                max_items=max_items,
                headless=headless,
            )

            print(f"[{source}] Extracted {len(source_results)} usable records.")
            results.extend(source_results)

        except Exception as exc:
            print(f"[ERROR] {source}: {type(exc).__name__}: {exc}")

    return [item.to_dict() for item in results]


if __name__ == "__main__":
    import json

    for source_name in SOURCES:
        print(f"\n--- {source_name} ---")
        items = collect_source(source_name, max_items=3, headless=False)
        print(json.dumps([item.to_dict() for item in items], indent=2, ensure_ascii=False))
