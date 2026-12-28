"""Split source files into chunks that follow the structure of the code.

- Python: one chunk per top-level function or class, found with the `ast` module.
  Large classes are split into one chunk per method, each prefixed with its class line.
  Module-level code between definitions (imports, constants, scripts) becomes its own chunk.
- Markdown: one chunk per heading section.
- Everything else: overlapping windows of lines.

Every chunk keeps its file path and line range, so answers can cite `path:start-end`.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

MAX_CHUNK_LINES = 120     # functions or sections longer than this are split into windows
WINDOW_LINES = 60         # window size for files without structure we understand
WINDOW_OVERLAP = 10
MIN_MODULE_LINES = 3      # module-level gaps shorter than this (blank lines, a lone import) are skipped


@dataclass
class Chunk:
    path: str
    start: int            # 1-based, inclusive
    end: int              # 1-based, inclusive
    text: str
    symbol: str = ""      # e.g. "select_files" or "GitHubRepo.read"
    kind: str = "text"    # function | class | method | module | section | text
    context: str = field(default="", repr=False)  # e.g. the "class X:" line for methods

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"

    @property
    def embed_text(self) -> str:
        """Text used for embedding and keyword search: location and symbol help retrieval."""
        header = f"File: {self.path}"
        if self.symbol:
            header += f"\n{self.kind.capitalize()}: {self.symbol}"
        body = f"{self.context}\n{self.text}" if self.context else self.text
        return f"{header}\n\n{body}"


def _slice(lines: list[str], start: int, end: int) -> str:
    return "\n".join(lines[start - 1:end])


def _windows(path: str, lines: list[str], start: int, end: int, symbol: str = "",
             kind: str = "text", context: str = "") -> list[Chunk]:
    """Split lines[start..end] into overlapping windows."""
    if end - start + 1 <= MAX_CHUNK_LINES:
        text = _slice(lines, start, end)
        return [Chunk(path, start, end, text, symbol, kind, context)] if text.strip() else []
    chunks, s = [], start
    while s <= end:
        e = min(s + WINDOW_LINES - 1, end)
        text = _slice(lines, s, e)
        if text.strip():
            chunks.append(Chunk(path, s, e, text, symbol, kind, context))
        if e == end:
            break
        s = e - WINDOW_OVERLAP + 1
    return chunks


# --------------------------------------------------------------------------- #
# Python
# --------------------------------------------------------------------------- #

def _node_start(node: ast.AST) -> int:
    """First line of a definition, including its decorators."""
    decorators = getattr(node, "decorator_list", [])
    return min([d.lineno for d in decorators] + [node.lineno])


def chunk_python(path: str, source: str) -> list[Chunk]:
    tree = ast.parse(source)  # raises SyntaxError; caller falls back to windows
    lines = source.splitlines()
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    chunks: list[Chunk] = []
    covered_until = 0

    def module_gap(a: int, b: int):
        if b - a + 1 >= MIN_MODULE_LINES and _slice(lines, a, b).strip():
            chunks.extend(_windows(path, lines, a, b, kind="module"))

    for node in tree.body:
        if not isinstance(node, defs):
            continue
        start, end = _node_start(node), node.end_lineno
        module_gap(covered_until + 1, start - 1)
        covered_until = end

        if isinstance(node, ast.ClassDef) and end - start + 1 > MAX_CHUNK_LINES:
            chunks.extend(_split_class(path, lines, node, start))
        else:
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            chunks.extend(_windows(path, lines, start, end, node.name, kind))

    module_gap(covered_until + 1, len(lines))
    return chunks


def _split_class(path: str, lines: list[str], node: ast.ClassDef, start: int) -> list[Chunk]:
    """One chunk for the class header (docstring, attributes), one per method."""
    methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    class_line = lines[node.lineno - 1].strip()
    chunks: list[Chunk] = []

    header_end = (_node_start(methods[0]) - 1) if methods else node.end_lineno
    chunks.extend(_windows(path, lines, start, header_end, node.name, "class"))

    for m in methods:
        chunks.extend(_windows(path, lines, _node_start(m), m.end_lineno,
                               f"{node.name}.{m.name}", "method", context=class_line))
    return chunks


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #

_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


def chunk_markdown(path: str, source: str) -> list[Chunk]:
    lines = source.splitlines()
    starts, titles, in_fence = [], [], False
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence    # '#' inside code blocks is a comment, not a heading
        elif not in_fence and (m := _HEADING.match(line)):
            starts.append(i)
            titles.append(m.group(1))
    if not starts or starts[0] != 1:
        starts.insert(0, 1)
        titles.insert(0, "")
    chunks = []
    for idx, (s, title) in enumerate(zip(starts, titles)):
        e = starts[idx + 1] - 1 if idx + 1 < len(starts) else len(lines)
        chunks.extend(_windows(path, lines, s, e, title, "section"))
    return chunks


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def chunk_file(path: str, source: str) -> list[Chunk]:
    if not source.strip():
        return []
    lower = path.lower()
    if lower.endswith(".py"):
        try:
            return chunk_python(path, source)
        except (SyntaxError, ValueError):
            pass  # e.g. Python 2 code or a template; fall through to plain windows
    elif lower.endswith((".md", ".markdown")):
        return chunk_markdown(path, source)
    lines = source.splitlines()
    return _windows(path, lines, 1, len(lines))
