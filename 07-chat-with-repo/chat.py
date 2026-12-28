"""Answer questions about an indexed repo.

1. Rewrite: a follow-up such as "and where is it called?" is rewritten into a standalone
   search query using the conversation so far, so retrieval knows what "it" means.
2. Retrieve: hybrid search returns the most relevant chunks.
3. Answer: the model answers from those chunks only and cites them as [1], [2] ...
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator

from dotenv import load_dotenv
from openai import OpenAI

from index import Hit, RepoIndex

load_dotenv(override=True)

# "nanogpt" calls an API; "hf" runs an open Hugging Face model here (the default on a Space)
CHAT_BACKEND = os.getenv("CHAT_BACKEND", "hf" if os.getenv("SPACE_ID") else "nanogpt").lower()
CHAT_MODEL = os.getenv("CHAT_MODEL", "openai/gpt-4o-mini")
MAX_EXCERPT_CHARS = 8_000   # minified files can have enormous lines
HISTORY_MESSAGES = 6   # earlier messages sent along with each question

REWRITE_SYSTEM = """\
You turn the user's latest message into a standalone search query for a codebase.
Use the conversation to resolve words like "it", "that function" or "there".
Keep identifiers (function, class, file names) exactly as written.
Return only the query, on one line, with no quotes or explanation."""

ANSWER_SYSTEM = """\
You answer questions about the code repository "{repo}".
You are given numbered excerpts from the repository. Rules:
- Use only the excerpts. If they don't contain the answer, say so plainly and suggest
  what to search for instead. Do not guess about code you cannot see.
- Cite the excerpts you used with their numbers in square brackets, like [2] or [1][3],
  right after the sentence they support.
- Refer to functions, classes and files by their real names, in `code` formatting.
- Show short code snippets only when they help; keep the answer focused."""


def make_client():
    if CHAT_BACKEND == "hf":
        from local_llm import LocalChat   # imported only when needed: it loads the model
        return LocalChat()
    if CHAT_BACKEND != "nanogpt":
        raise ValueError("CHAT_BACKEND must be 'nanogpt' or 'hf'")
    key = os.getenv("NANOGPT_API_KEY")
    if not key:
        raise RuntimeError("NANOGPT_API_KEY is missing. Add it to .env.")
    return OpenAI(base_url="https://api.nano-gpt.com/api/v1", api_key=key)


def rewrite_query(client, question: str, history: list[dict]) -> str:
    """Make a follow-up question standalone. First questions are used as they are."""
    if not history:
        return question
    if CHAT_BACKEND == "hf":
        # A second model call would use up more of the visitor's GPU quota. Searching with
        # the previous question as well is enough to tell what "it" refers to.
        previous = [m["content"] for m in history if m["role"] == "user"]
        return f"{previous[-1][:500]} {question}" if previous else question
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-HISTORY_MESSAGES:])
    try:
        r = client.chat.completions.create(
            model=CHAT_MODEL, temperature=0, max_tokens=100,
            messages=[{"role": "system", "content": REWRITE_SYSTEM},
                      {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest message: {question}"}])
        text = (r.choices[0].message.content or "").strip().splitlines()
        return text[0].strip('"') if text and text[0].strip() else question
    except Exception:
        return question   # retrieval still works with the original wording


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for n, h in enumerate(hits, 1):
        c = h.chunk
        label = f"[{n}] {c.path} lines {c.start}-{c.end}"
        if c.symbol:
            label += f" ({c.kind} {c.symbol})"
        body = f"{c.context}\n    ...\n{c.text}" if c.context else c.text
        if len(body) > MAX_EXCERPT_CHARS:
            body = body[:MAX_EXCERPT_CHARS] + "\n... (cut)"
        blocks.append(f"{label}\n```\n{body}\n```")
    return "\n\n".join(blocks)


def format_sources(hits: list[Hit], index: RepoIndex, answer: str = "") -> str:
    """Markdown list of sources. Cited ones first, if the answer is known."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    lines = []
    for n, h in enumerate(hits, 1):
        c = h.chunk
        loc = f"{c.path}:{c.start}-{c.end}"
        loc = f"[{loc}]({index.url(c)})" if index.url(c) else f"`{loc}`"
        sym = f" `{c.symbol}`" if c.symbol else ""
        mark = "" if not cited or n in cited else " (not cited)"
        lines.append(f"[{n}] {loc}{sym}, found by {h.found_by}{mark}")
    if cited:
        lines.sort(key=lambda line: "(not cited)" in line)
    return "\n".join(f"- {line}" for line in lines)


def answer(client, index: RepoIndex, embedder, question: str,
           history: list[dict], k: int = 8) -> tuple[list[Hit], str, Iterator[str]]:
    """Returns (hits, search_query, stream of answer text chunks)."""
    query = rewrite_query(client, question, history)
    hits = index.search(query, embedder, k=k)

    messages = [{"role": "system", "content": ANSWER_SYSTEM.format(repo=index.name)}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-HISTORY_MESSAGES:]]
    messages.append({"role": "user", "content":
                     f"Excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}"})

    if CHAT_BACKEND == "hf":
        return hits, query, client.stream(messages)

    def stream() -> Iterator[str]:
        resp = client.chat.completions.create(model=CHAT_MODEL, messages=messages,
                                              temperature=0.2, stream=True)
        got_text = False
        for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                got_text = True
                yield chunk.choices[0].delta.content
        if not got_text:
            raise RuntimeError(f"{CHAT_MODEL} returned no text. Try another CHAT_MODEL.")

    return hits, query, stream()
