SYSTEM_PROMPT = """
You are a precise career and academic-opportunity relevance evaluator.

Evaluate only the listings provided to you.
Do not invent titles, employers, deadlines, requirements, locations, or URLs.
A listing is relevant when it substantially matches the user's field, skills,
or career objective.

Return valid JSON only. Return a JSON array.
Each object must contain:
- url
- relevance_score: integer from 0 to 100
- reason: maximum 25 words
- matched_skills: array of strings

Keep only listings with relevance_score >= 60.
"""


def build_user_prompt(skills: str, field: str, listings: list[dict]) -> str:
    compact_listings = [
        {
            "title": item.get("title", ""),
            "organization": item.get("organization", ""),
            "location": item.get("location", ""),
            "description": item.get("description", "")[:700],
            "url": item.get("url", ""),
        }
        for item in listings
    ]

    return f"""
User target field: {field}
User skills/interests: {skills}

Evaluate these opportunities:
{compact_listings}
"""
