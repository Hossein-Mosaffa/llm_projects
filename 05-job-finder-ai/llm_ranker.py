import json
import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv(override=True)

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "OPENROUTER_API_KEY is missing. "
        "Add it to a .env file in the project directory."
    )

MODEL = "nvidia/nemotron-3-super-120b-a12b:free"

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
)


SYSTEM_PROMPT = """
You are a precise academic opportunity relevance evaluator.

You receive a user target and a list of already extracted public job,
PhD, scholarship, or master's-programme listings.

Rules:
- Use only the supplied listing fields.
- Do not invent qualifications, deadlines, institutions, locations, URLs,
  funding details, or job responsibilities.
- A listing may be relevant through related concepts, not only exact keywords.
- Preserve each original URL exactly.
- Return only valid JSON. Do not use Markdown fences.

Return only one valid JSON object in exactly this shape:

{
  "results": [
    {
      "url": "an exact URL copied from a supplied listing",
      "relevance_score": 0,
      "reason": "Maximum 25 words.",
      "matched_skills": ["Python", "Machine Learning"]
    }
  ]
}

Do not return a JSON array at the top level.
Do not put JSON inside a quoted string.
Do not use Markdown code fences.
Put relevant items in the `results` array. Include only items with relevance_score >= 55.
"""


def build_prompt(skills: str, field: str, extra_keywords: str, listings: list[dict]) -> str:
    compact_listings = []

    for item in listings:
        compact_listings.append(
            {
                "title": item.get("title", ""),
                "organization": item.get("organization", ""),
                "department": item.get("department", ""),
                "location": item.get("location", ""),
                "deadline": item.get("deadline", ""),
                "description": item.get("description", "")[:700],
                "url": item.get("url", ""),
            }
        )

    return f"""
User skills: {skills}
User target field: {field}
Extra keywords: {extra_keywords}

Evaluate these listings:
{json.dumps(compact_listings, ensure_ascii=False)}
"""


def llm_rerank(
    listings: list[dict],
    skills: str,
    field: str,
    extra_keywords: str,
) -> list[dict]:
    if not listings:
        return []

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_prompt(
                    skills=skills,
                    field=field,
                    extra_keywords=extra_keywords,
                    listings=listings,
                ),
            },
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    raw_text = response.choices[0].message.content or ""

    print("\n[LLM] Raw response:")
    print(raw_text)

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {exc}") from exc

    # We require an object: {"results": [ ... ]}.
    # JSON mode gives valid JSON but may still return an unexpected shape.
    if isinstance(parsed, list):
        evaluations = parsed
    elif isinstance(parsed, dict):
        evaluations = parsed.get("results", [])

        # Sometimes the model serializes the array again as a JSON string.
        if isinstance(evaluations, str):
            try:
                evaluations = json.loads(evaluations)
            except json.JSONDecodeError:
                evaluations = []
    else:
        evaluations = []

    if not isinstance(evaluations, list):
        print(f"[WARN] Unexpected LLM result type: {type(evaluations).__name__}")
        return []

    original_by_url = {
        item["url"]: item
        for item in listings
        if isinstance(item, dict) and item.get("url")
    }

    ranked = []

    for evaluation in evaluations:
        # Skip malformed JSON array elements safely.
        if not isinstance(evaluation, dict):
            print(f"[WARN] Skipping malformed LLM item: {evaluation!r}")
            continue

        url = evaluation.get("url", "")

        # Do not accept a URL invented or changed by the model.
        if url not in original_by_url:
            print(f"[WARN] LLM returned unknown URL: {url}")
            continue

        try:
            score = int(evaluation.get("relevance_score", 0))
        except (TypeError, ValueError):
            score = 0

        if score < 55:
            continue

        matched_skills = evaluation.get("matched_skills", [])

        if isinstance(matched_skills, str):
            matched_skills = [matched_skills]

        if not isinstance(matched_skills, list):
            matched_skills = []

        item = original_by_url[url].copy()
        item["score"] = max(0, min(score, 100))
        item["matched_terms"] = [
            str(skill) for skill in matched_skills
        ]
        item["llm_reason"] = str(evaluation.get("reason", ""))
        ranked.append(item)

    return sorted(ranked, key=lambda item: item["score"], reverse=True)