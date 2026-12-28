"""Tests that run offline: no API key, no model download."""

import hashlib
import math
import textwrap

import chromadb
import pytest

from chat import format_context, format_sources
from chunker import MAX_CHUNK_LINES, chunk_file
from index import build_index, collection_name, rrf, tokenize
from sources import LocalRepo


class FakeEmbedder:
    """Hashed bag-of-words vectors: deterministic and good enough to test the plumbing."""
    name = "fake:bow"

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 128
            for tok in tokenize(t):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 128] += 1
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


PY_SOURCE = textwrap.dedent('''\
    """Module docstring."""
    import os
    import re

    LIMIT = 10


    @decorator
    def first(x):
        return x + 1


    class Small:
        def method(self):
            return 1


    if __name__ == "__main__":
        first(1)
        print("done")
        print("bye")
''')


def test_python_chunks_follow_definitions():
    chunks = chunk_file("pkg/mod.py", PY_SOURCE)
    by_symbol = {c.symbol: c for c in chunks}
    assert by_symbol["first"].kind == "function"
    assert by_symbol["first"].text.startswith("@decorator")   # decorator included
    assert by_symbol["Small"].kind == "class"
    kinds = [c.kind for c in chunks]
    assert kinds.count("module") == 2                         # imports at top, script at bottom
    assert all(c.path == "pkg/mod.py" for c in chunks)


def test_large_class_is_split_into_methods():
    methods = "\n".join(f"    def m{i}(self):\n" + "        x = 1\n" * 20 for i in range(8))
    source = f"class Big:\n    \"\"\"Doc.\"\"\"\n{methods}"
    chunks = chunk_file("big.py", source)
    method_chunks = [c for c in chunks if c.kind == "method"]
    assert len(method_chunks) == 8
    assert method_chunks[0].symbol == "Big.m0"
    assert method_chunks[0].context == "class Big:"
    assert "class Big:" in method_chunks[0].embed_text


def test_long_function_is_windowed_with_overlap():
    body = "\n".join(f"    x{i} = {i}" for i in range(300))
    chunks = chunk_file("long.py", f"def huge():\n{body}\n")
    assert len(chunks) > 1
    assert all(c.symbol == "huge" for c in chunks)
    assert all(c.end - c.start + 1 <= MAX_CHUNK_LINES for c in chunks)
    assert chunks[1].start <= chunks[0].end                   # windows overlap


def test_syntax_error_falls_back_to_windows():
    chunks = chunk_file("old.py", "print 'python 2'\n")
    assert len(chunks) == 1 and chunks[0].kind == "text"


def test_markdown_split_by_heading_ignoring_code_fences():
    md = "Intro\n\n# Install\nrun this\n```bash\n# not a heading\n```\n## Usage\nuse it\n"
    chunks = chunk_file("README.md", md)
    assert [c.symbol for c in chunks] == ["", "Install", "Usage"]


def test_tokenize_splits_identifiers():
    assert {"select_files", "select", "files"} <= set(tokenize("select_files"))
    assert {"selectfiles", "select", "files"} <= set(tokenize("selectFiles"))


def test_rrf_rewards_items_found_by_both():
    fused = dict(rrf([["a", "b", "c"], ["c", "d"]]))
    assert max(fused, key=fused.get) == "c"


def test_collection_name_is_valid_for_chroma():
    name = collection_name("github:Some/Repo-Name@main/sub dir", "openrouter:openai/x")
    assert 3 <= len(name) <= 63 and name[0].isalnum() and name[-1].isalnum()


@pytest.fixture
def indexed(tmp_path):
    (tmp_path / "auth.py").write_text(textwrap.dedent('''\
        def check_password(user, password):
            """Verify a user's password against the stored hash."""
            return hash_password(password) == user.password_hash


        def hash_password(password):
            return sha256(password)
    '''))
    (tmp_path / "billing.py").write_text(textwrap.dedent('''\
        def create_invoice(customer, amount):
            """Create an invoice and send it by email."""
            return Invoice(customer, amount)
    '''))
    (tmp_path / "README.md").write_text("# Demo\nA demo project.\n")
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=secret")
    client = chromadb.EphemeralClient()
    return build_index(LocalRepo(tmp_path), FakeEmbedder(), log=lambda *_: None, client=client), client


def test_index_never_contains_secrets(indexed):
    index, _ = indexed
    assert not any(".env" in c.path for c in index.chunks.values())
    assert not any("secret" in c.text for c in index.chunks.values())


@pytest.mark.parametrize("mode", ["hybrid", "keyword", "vector"])
def test_search_finds_the_right_function(indexed, mode):
    index, _ = indexed
    hits = index.search("where is the password checked", FakeEmbedder(), k=3, mode=mode)
    assert hits[0].chunk.symbol == "check_password"


def test_saved_index_is_reused(indexed, tmp_path):
    index, client = indexed
    messages = []
    again = build_index(LocalRepo(tmp_path), FakeEmbedder(), log=messages.append, client=client)
    assert len(again) == len(index) and "saved index" in messages[0]


def test_failed_build_leaves_no_partial_index(tmp_path):
    (tmp_path / "a.py").write_text("def a():\n    return 1\n")

    class Broken(FakeEmbedder):
        def embed(self, texts):
            raise RuntimeError("API down")

    client = chromadb.EphemeralClient()
    with pytest.raises(RuntimeError):
        build_index(LocalRepo(tmp_path), Broken(), log=lambda *_: None, client=client)
    name = collection_name(f"local:{tmp_path.resolve()}", Broken.name)
    assert name not in [c.name for c in client.list_collections()]


def test_context_and_sources_formatting(indexed):
    index, _ = indexed
    hits = index.search("invoice", FakeEmbedder(), k=2)
    ctx = format_context(hits)
    assert ctx.startswith("[1] billing.py lines 1-3 (function create_invoice)")
    src = format_sources(hits, index, answer="Invoices are created here [1].")
    assert src.splitlines()[0].startswith("- [1] `billing.py:1-3`")
    assert "(not cited)" in src
