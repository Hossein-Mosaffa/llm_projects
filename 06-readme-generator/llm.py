"""The two LLM steps: pick the important files, then write the README.

Step 1 returns JSON and is validated against the real file list, so the model
cannot make up paths. If it fails, a simple heuristic picks the files instead.
Step 2 streams the README text back chunk by chunk.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import PurePosixPath

from dotenv import load_dotenv
from openai import OpenAI

from prompts import SELECT_SYSTEM, SELECT_USER, WRITE_SYSTEM, WRITE_USER
from sources import RepoFile

load_dotenv(override=True)

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")

MAX_LISTED_FILES = 600        # file-list lines sent to the model
MAX_CHARS_PER_FILE = 12_000   # each selected file is cut to this length
MAX_TOTAL_CHARS = 70_000      # budget for all selected file contents together


def make_client() -> OpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing. Add it to a .env file in the project folder."
        )
    return OpenAI(base_url=BASE_URL, api_key=api_key)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def format_file_list(files: list[RepoFile], with_sizes: bool = True) -> str:
    lines = [f"{f.path} ({f.size} bytes)" if with_sizes else f.path
             for f in files[:MAX_LISTED_FILES]]
    if len(files) > MAX_LISTED_FILES:
        lines.append(f"... and {len(files) - MAX_LISTED_FILES} more files not shown")
    return "\n".join(lines)


def extract_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating fences and extra text."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


# Files that usually say the most about a project, by name.
_PRIORITY_NAMES = {
    "readme.md": 0, "pyproject.toml": 1, "requirements.txt": 1, "package.json": 1,
    "setup.py": 1, "setup.cfg": 2, "cargo.toml": 1, "go.mod": 1, "dockerfile": 2,
    "docker-compose.yml": 2, "makefile": 2, ".env.example": 2, "main.py": 3,
    "app.py": 3, "cli.py": 3, "__main__.py": 3, "index.js": 3, "index.ts": 3,
    "main.go": 3, "main.rs": 3,
}
_CODE_EXTS = {".py", ".js", ".ts", ".tsx", ".go", ".rs", ".java", ".rb", ".ipynb"}


def heuristic_select(files: list[RepoFile], max_files: int) -> list[str]:
    """Fallback file choice: manifests and entry points first, then shallow code."""
    def score(f: RepoFile) -> tuple:
        p = PurePosixPath(f.path)
        depth = len(p.parts) - 1
        name_rank = _PRIORITY_NAMES.get(p.name.lower(), 10)
        is_test = any(part.lower().startswith("test") for part in p.parts)
        code_rank = 0 if p.suffix in _CODE_EXTS else 1
        return (name_rank, is_test, code_rank, depth, -f.size)

    return [f.path for f in sorted(files, key=score)[:max_files]]


# --------------------------------------------------------------------------- #
# Step 1: choose files
# --------------------------------------------------------------------------- #

def select_files(
    client: OpenAI, model: str, name: str, description: str,
    files: list[RepoFile], max_files: int = 12,
) -> tuple[list[str], bool]:
    """Return (paths, used_llm). Falls back to the heuristic on any failure."""
    if len(files) <= max_files:
        return [f.path for f in files], False

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system",
                 "content": SELECT_SYSTEM.replace("{max_files}", str(max_files))},
                {"role": "user", "content": SELECT_USER.format(
                    name=name, description=description or "(none)",
                    file_list=format_file_list(files))},
            ],
            temperature=0,
        )
        data = extract_json(resp.choices[0].message.content or "")
        known = {f.path for f in files}
        chosen = []
        for path in data.get("files", []):
            # keep only real paths, in order, without duplicates
            if isinstance(path, str) and path in known and path not in chosen:
                chosen.append(path)
        if chosen:
            return chosen[:max_files], True
    except Exception:
        pass
    return heuristic_select(files, max_files), False


# --------------------------------------------------------------------------- #
# Step 2: write the README
# --------------------------------------------------------------------------- #

def build_contents(read, paths: list[str]) -> tuple[str, list[str]]:
    """Read selected files within the character budget.

    `read` is a callable path -> text | None. Returns (contents_text, skipped_paths).
    """
    blocks, skipped, used = [], [], 0
    for path in paths:
        if used >= MAX_TOTAL_CHARS:
            skipped.append(path)
            continue
        try:
            text = read(path)
        except Exception:
            text = None
        if not text:
            skipped.append(path)
            continue
        limit = min(MAX_CHARS_PER_FILE, MAX_TOTAL_CHARS - used)
        if len(text) > limit:
            text = text[:limit] + "\n... [truncated]"
        blocks.append(f"===== FILE: {path} =====\n{text}")
        used += len(text)
    return "\n\n".join(blocks), skipped


def write_readme(
    client: OpenAI, model: str, name: str, description: str,
    files: list[RepoFile], contents: str,
) -> Iterator[str]:
    """Stream README Markdown from the model, yielding text chunks."""
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": WRITE_SYSTEM},
            {"role": "user", "content": WRITE_USER.format(
                name=name, description=description or "(none)",
                tree=format_file_list(files, with_sizes=False), contents=contents)},
        ],
        temperature=0.2,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def clean_markdown(text: str) -> str:
    """Remove a code fence the model may have wrapped the whole README in."""
    text = text.strip()
    m = re.match(r"^```(?:markdown|md)?\s*\n(.*)\n```$", text, re.DOTALL)
    return (m.group(1) if m else text).strip() + "\n"
