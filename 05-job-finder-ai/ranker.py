import re


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def parse_terms(skills: str, field: str) -> list[str]:
    combined = f"{skills},{field}"
    return [item.strip().lower() for item in combined.split(",") if item.strip()]


def score_listing(item: dict, terms: list[str]) -> tuple[int, list[str]]:
    searchable = normalize(
        " ".join(
            [
                item.get("title", ""),
                item.get("organization", ""),
                item.get("location", ""),
                item.get("description", ""),
            ]
        )
    )

    matched = [term for term in terms if term in searchable]
    title_text = normalize(item.get("title", ""))

    title_bonus = sum(2 for term in terms if term in title_text)
    score = len(matched) + title_bonus

    return score, matched


def rank_listings(items: list[dict], skills: str, field: str) -> list[dict]:
    terms = parse_terms(skills, field)
    ranked = []

    for item in items:
        score, matched = score_listing(item, terms)

        if score == 0:
            continue

        item = item.copy()
        item["score"] = score
        item["matched_terms"] = ", ".join(matched)
        ranked.append(item)

    return sorted(ranked, key=lambda x: x["score"], reverse=True)
