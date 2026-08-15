"""Gradio interface for the job / PhD / scholarship finder.

Run:
    python app.py

Prerequisite: save the provided collector as scraper.py in this same directory.
"""

from __future__ import annotations

from llm_ranker import llm_rerank

from datetime import datetime, timezone
from pathlib import Path
import re

import gradio as gr
import pandas as pd

from scraper import SOURCES, collect_sources


OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

TABLE_COLUMNS = [
    "Title",
    "Organization",
    "Department",
    "Location",
    "Deadline",
    "Source",
    "Match",
    "Score",
    "Why relevant",
    "Link",
]

def clean_text(value: str | None) -> str:
    return " ".join((value or "").split())


def parse_terms(skills: str, field: str, extra_keywords: str) -> list[str]:
    raw = f"{skills}, {field}, {extra_keywords}"

    terms = [
        clean_text(part).lower()
        for part in re.split(r"[,;\n]", raw)
        if clean_text(part)
    ]

    synonyms = {
        "artificial intelligence": ["ai", "machine learning", "intelligent systems"],
        "machine learning": ["ml", "deep learning", "data science"],
        "llm": ["large language model", "generative ai", "nlp"],
        "rag": ["retrieval augmented generation", "information retrieval"],
        "control systems": [
            "automation",
            "robotics",
            "embedded systems",
            "cyber physical systems",
            "intelligent systems",
        ],
    }

    expanded = []

    for term in terms:
        expanded.append(term)
        expanded.extend(synonyms.get(term, []))

    return list(dict.fromkeys(expanded))

def score_listing(item: dict, terms: list[str]) -> tuple[int, list[str]]:
    """Simple, transparent relevance score that needs no external LLM API."""
    title = clean_text(item.get("title")).lower()
    searchable = " ".join(
        [
            title,
            clean_text(item.get("organization")).lower(),
            clean_text(item.get("department")).lower(),
            clean_text(item.get("location")).lower(),
            clean_text(item.get("description")).lower(),
        ]
    )

    matched = []

    for term in terms:
        if term in searchable:
            matched.append(term)
            continue

        words = term.split()

        if len(words) > 1 and all(word in searchable for word in words):
            matched.append(term)
    title_hits = sum(1 for term in terms if term in title)
    score = len(matched) + (title_hits * 2)
    return score, matched


def rank_listings(items: list[dict], skills: str, field: str, extra_keywords: str) -> list[dict]:
    terms = parse_terms(skills, field, extra_keywords)

    if not terms:
        return []

    ranked: list[dict] = []
    seen_urls: set[str] = set()

    for item in items:
        url = item.get("url", "")
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        score, matched = score_listing(item, terms)
        if score == 0:
            continue

        enriched = item.copy()
        enriched["score"] = score
        enriched["matched_terms"] = matched
        ranked.append(enriched)

    return sorted(ranked, key=lambda item: item["score"], reverse=True)


def markdown_link(url: str) -> str:
    if not url:
        return ""
    return f"[Open listing]({url})"


def result_dataframe(items: list[dict]) -> pd.DataFrame:
    rows = []
    for item in items:
        rows.append(
            {
                "Title": item.get("title", ""),
                "Organization": item.get("organization", ""),
                "Department": item.get("department", ""),
                "Location": item.get("location", ""),
                "Deadline": item.get("deadline", ""),
                "Source": item.get("source", ""),
                "Match": ", ".join(item.get("matched_terms", [])),
                "Score": item.get("score", 0),
                "Why relevant": item.get("llm_reason", ""),
                "Link": markdown_link(item.get("url", "")),
            }
        )
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def make_csv(items: list[dict]) -> str | None:
    if not items:
        return None

    now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"opportunities_{now}.csv"

    export_rows = []
    for item in items:
        export_rows.append(
            {
                "title": item.get("title", ""),
                "organization": item.get("organization", ""),
                "department": item.get("department", ""),
                "location": item.get("location", ""),
                "deadline": item.get("deadline", ""),
                "source": item.get("source", ""),
                "matched_terms": ", ".join(item.get("matched_terms", [])),
                "score": item.get("score", 0),
                "description": item.get("description", ""),
                "url": item.get("url", ""),
            }
        )

    pd.DataFrame(export_rows).to_csv(path, index=False)
    return str(path)


def search_opportunities(
    skills: str,
    field: str,
    extra_keywords: str,
    selected_sources: list[str],
    max_results: int,
):
    skills = clean_text(skills)
    field = clean_text(field)
    extra_keywords = clean_text(extra_keywords)
    max_results = int(max_results)

    if not any([skills, field, extra_keywords]):
        return (
            gr.update(value="⚠️ Enter at least one skill, target field, or extra keyword."),
            result_dataframe([]),
            None,
        )

    if not selected_sources:
        return (
            gr.update(value="⚠️ Select at least one source."),
            result_dataframe([]),
            None,
        )

    # Fetch extra candidates so ranking still has a useful pool after filtering.
    raw_items = collect_sources(
        selected_sources=selected_sources,
        max_items=max(20, max_results * 3),
        headless=True,
    )

    #============================================================================
    keyword_ranked = rank_listings(
    items=raw_items,
    skills=skills,
    field=field,
    extra_keywords=extra_keywords,
    )

    # If exact keywords find nothing, ask the LLM to semantically evaluate a
    # bounded set of extracted listings rather than returning an empty result.
    candidates = (keyword_ranked or raw_items)[:30]

    try:
        llm_ranked = llm_rerank(
            listings=candidates,
            skills=skills,
            field=field,
            extra_keywords=extra_keywords,
        )
    except Exception as exc:
        print(f"[WARN] LLM reranking failed: {type(exc).__name__}: {exc}")
        llm_ranked = []

    final_items = (llm_ranked or keyword_ranked)[:max_results]

    #============================================================================
    if not raw_items:
        status = (
            "⚠️ No listings were extracted. Try one source at a time with "
            "`headless=False` in scraper.py to inspect selectors or cookie banners."
        )
        return gr.update(value=status), result_dataframe([]), None

    if not final_items:
        status = (
            f"Found {len(raw_items)} listings, but none matched your keywords. "
            "Try broader terms such as `machine learning`, `computer science`, or `data`."
        )
        return gr.update(value=status), result_dataframe([]), None

    csv_path = make_csv(final_items)
    status = (
        f"✅ Extracted {len(raw_items)} listings and found {len(final_items)} relevant results. "
        "Use **Open listing** to verify the original opportunity, eligibility, and deadline."
    )

    return gr.update(value=status), result_dataframe(final_items), csv_path


with gr.Blocks(title="Academic Opportunity Finder", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
# Academic Opportunity Finder
Search public listings from **AcademicPositions**, **FindAPhD**, **Erasmus Mundus**, and **Nature Careers**.

Enter your target field and skills. The app extracts current listing cards, ranks them with transparent keyword matching, and returns direct source links.
"""
    )

    with gr.Row():
        with gr.Column(scale=1):
            skills_input = gr.Textbox(
                label="Skills",
                placeholder="Python, PyTorch, LLM, RAG, NLP",
                lines=3,
            )
            field_input = gr.Textbox(
                label="Target field",
                placeholder="Artificial intelligence, machine learning research",
                lines=2,
            )
            keywords_input = gr.Textbox(
                label="Extra keywords (optional)",
                placeholder="Healthcare, robotics, control systems",
                lines=2,
            )

        with gr.Column(scale=1):
            source_input = gr.CheckboxGroup(
                choices=list(SOURCES.keys()),
                value=list(SOURCES.keys()),
                label="Sources",
            )
            result_limit = gr.Slider(
                minimum=5,
                maximum=50,
                value=15,
                step=5,
                label="Maximum final results",
            )
            search_button = gr.Button("Find opportunities", variant="primary")

    status_output = gr.Markdown("Enter a search and click **Find opportunities**.")

    results_output = gr.Dataframe(
        headers=TABLE_COLUMNS,
        datatype=["str", "str", "str", "str", "str", "str", "str", "number", "str", "markdown",],
        value=result_dataframe([]),
        interactive=False,
        wrap=True,
        label="Ranked opportunities",
        column_widths=[300, 170, 160, 130, 130, 140, 160, 70, 130],
    )

    csv_output = gr.File(
        label="Download CSV results",
        file_types=[".csv"],
        visible=True,
    )

    gr.Markdown(
        """
### Notes
- Results link to external sources. Always verify eligibility, application instructions, and deadlines on the original page.
- Source layouts can change. If a source produces zero records, run its scraper with `headless=False` and update the CSS selectors.
- Use reasonable request rates and follow each source's terms and robots policy. This app does not bypass access controls.
"""
    )

    search_button.click(
        fn=search_opportunities,
        inputs=[skills_input, field_input, keywords_input, source_input, result_limit],
        outputs=[status_output, results_output, csv_output],
    )


if __name__ == "__main__":
    demo.launch()
