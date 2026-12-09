"""Tests that run without network access or an API key."""

import json

import pytest

from llm import build_contents, clean_markdown, extract_json, heuristic_select
from sources import LocalRepo, RepoFile, notebook_to_text, parse_github_url, should_skip


@pytest.mark.parametrize("url, expected", [
    ("https://github.com/owner/repo", ("owner", "repo", None, None)),
    ("https://github.com/owner/repo.git", ("owner", "repo", None, None)),
    ("github.com/owner/repo/", ("owner", "repo", None, None)),
    ("owner/repo", ("owner", "repo", None, None)),
    ("https://github.com/o/r/tree/dev", ("o", "r", "dev", None)),
    ("https://github.com/o/r/tree/main/05-job-finder-ai", ("o", "r", "main", "05-job-finder-ai")),
])
def test_parse_github_url(url, expected):
    assert parse_github_url(url) == expected


def test_parse_github_url_rejects_other_sites():
    with pytest.raises(ValueError):
        parse_github_url("https://gitlab.com/owner/repo")


@pytest.mark.parametrize("path, skipped", [
    (".env", True),
    ("config/.env.production", True),
    (".env.example", False),
    ("keys/server.pem", True),
    ("node_modules/x/index.js", True),
    ("uv.lock", True),
    ("assets/logo.png", True),
    ("src/main.py", False),
    ("README.md", False),
])
def test_should_skip(path, skipped):
    assert should_skip(path) is skipped


def test_should_skip_large_files():
    assert should_skip("data.csv", size=10_000_000)


def test_extract_json_handles_fences_and_extra_text():
    assert extract_json('```json\n{"files": ["a.py"]}\n```') == {"files": ["a.py"]}
    assert extract_json('Here you go: {"files": []} hope it helps') == {"files": []}


def test_heuristic_prefers_manifests_and_entry_points():
    files = [RepoFile("tests/test_x.py", 500), RepoFile("src/util.py", 800),
             RepoFile("pyproject.toml", 300), RepoFile("main.py", 900)]
    picked = heuristic_select(files, 2)
    assert picked == ["pyproject.toml", "main.py"]


def test_notebook_keeps_sources_drops_outputs():
    nb = {"cells": [{"cell_type": "code", "source": ["print(1)"], "outputs": [{"text": "HUGE"}]}]}
    text = notebook_to_text(json.dumps(nb))
    assert "print(1)" in text and "HUGE" not in text


def test_build_contents_respects_budget_and_skips_missing():
    texts = {"a.py": "x" * 20_000, "b.py": None}
    contents, skipped = build_contents(texts.get, ["a.py", "b.py"])
    assert "[truncated]" in contents
    assert skipped == ["b.py"]


def test_clean_markdown_strips_wrapping_fence():
    assert clean_markdown("```markdown\n# Title\n```") == "# Title\n"


def test_local_repo_never_lists_or_reads_secrets(tmp_path):
    (tmp_path / "main.py").write_text("print('hi')")
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=secret")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text("x")
    repo = LocalRepo(tmp_path)
    assert [f.path for f in repo.files] == ["main.py"]
    assert repo.read(".env") is None
    assert repo.read("../outside.txt") is None
