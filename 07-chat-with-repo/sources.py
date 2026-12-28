"""Load a repository's file list and file contents.

Two sources are supported:
- GitHubRepo: a public (or, with GITHUB_TOKEN, private) repo downloaded as one archive.
- LocalRepo:  a folder on disk.

Both expose the same interface: `name`, `description`, `files` and `read(path)`.
Files that are useless to an LLM (binaries, lock files, build folders) or that may
contain secrets (.env, private keys) are filtered out before anything is sent anywhere.
"""

from __future__ import annotations

import json
import os
import re
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests

GITHUB_API = "https://api.github.com"
REQUEST_TIMEOUT = 30
MAX_ARCHIVE_BYTES = 150_000_000      # compressed download
MAX_UNPACKED_BYTES = 1_000_000_000

# Folders that never help describe a project.
SKIP_DIRS = {
    ".git", ".github_cache", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".idea", ".vscode", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".ipynb_checkpoints", "site-packages", ".next", "target",
    "coverage", ".tox", ".eggs",
}

# Large generated files that add noise.
SKIP_FILES = {
    "uv.lock", "poetry.lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "Cargo.lock", "Gemfile.lock", "composer.lock", "Pipfile.lock", ".DS_Store",
}

BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".bmp", ".webp", ".svg", ".pdf",
    ".zip", ".gz", ".tar", ".tgz", ".7z", ".rar", ".whl", ".so", ".dll", ".dylib",
    ".exe", ".bin", ".pt", ".pth", ".onnx", ".safetensors", ".ckpt", ".h5",
    ".pkl", ".pickle", ".npy", ".npz", ".parquet", ".feather", ".mp3", ".mp4",
    ".wav", ".mov", ".avi", ".woff", ".woff2", ".ttf", ".eot", ".otf", ".db",
    ".sqlite", ".sqlite3", ".pyc", ".class", ".jar", ".xlsx", ".xls", ".docx",
}

# Files that may hold secrets. These are never read or sent to a model.
SECRET_PATTERNS = [
    re.compile(r"^\.env(\..+)?$"),          # .env, .env.local, .env.production ...
    re.compile(r".*\.(pem|key|p12|pfx|keystore|jks)$"),
    re.compile(r"^id_(rsa|dsa|ecdsa|ed25519)(\.pub)?$"),
    re.compile(r"^(credentials|secrets?|service[-_]account).*\.json$"),
    re.compile(r"^\.netrc$|^\.pypirc$|^\.npmrc$"),
]
SAFE_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}

# Files larger than this are left out of the list entirely.
MAX_FILE_BYTES = 300_000


@dataclass(frozen=True)
class RepoFile:
    path: str  # POSIX-style path relative to the repo root
    size: int  # bytes


def is_secret(path: str) -> bool:
    name = PurePosixPath(path).name
    if name in SAFE_ENV_TEMPLATES:
        return False
    return any(p.match(name) for p in SECRET_PATTERNS)


def should_skip(path: str, size: int = 0) -> bool:
    """True if a file should not be listed or sent to the model."""
    parts = PurePosixPath(path).parts
    if any(part in SKIP_DIRS for part in parts[:-1]):
        return True
    name = parts[-1]
    if name in SKIP_FILES or is_secret(path):
        return True
    if PurePosixPath(name).suffix.lower() in BINARY_EXTENSIONS:
        return True
    return size > MAX_FILE_BYTES


def notebook_to_text(raw: str) -> str:
    """Keep only the cell sources of a Jupyter notebook. Outputs are often huge."""
    try:
        nb = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    chunks = []
    for cell in nb.get("cells", []):
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        kind = cell.get("cell_type", "code")
        chunks.append(f"# %% [{kind}]\n{src.strip()}")
    return "\n\n".join(chunks)


def decode(data: bytes, path: str) -> str | None:
    """Return text, or None if the content looks binary."""
    if b"\x00" in data[:4096]:
        return None
    text = data.decode("utf-8", errors="replace")
    if path.endswith(".ipynb"):
        text = notebook_to_text(text)
    return text


# --------------------------------------------------------------------------- #
# GitHub
# --------------------------------------------------------------------------- #

_GITHUB_URL = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/"
    r"(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(?:\.git)?"
    r"(?:/tree/(?P<ref>[^/]+)(?:/(?P<subdir>.+?))?)?/?$"
)
_SHORTHAND = re.compile(r"^(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+)$")


def parse_github_url(url: str) -> tuple[str, str, str | None, str | None]:
    """Return (owner, repo, ref, subdir) from a GitHub URL or 'owner/repo'.

    Branch names containing '/' are not supported in /tree/ URLs.
    """
    url = url.strip()
    m = _GITHUB_URL.match(url) or _SHORTHAND.match(url)
    if not m:
        raise ValueError(f"Not a GitHub repository URL: {url!r}")
    groups = m.groupdict()
    return groups["owner"], groups["repo"], groups.get("ref"), groups.get("subdir")


class GitHubRepo:
    """A repo downloaded as one .tar.gz archive.

    Fetching files one by one through the REST API costs a request per file, and GitHub
    allows only 60 an hour without a token. An archive is a single download, and without
    a token it doesn't use the REST API at all. The archive is read in memory and never
    extracted to disk, so paths inside it can't write anywhere.
    """

    def __init__(self, url: str, token: str | None = None, use_env_token: bool = True):
        self.owner, self.repo, ref, subdir = parse_github_url(url)
        self.ref = ref or "HEAD"      # HEAD is the default branch
        self.subdir = (subdir or "").strip("/")
        self.description = ""
        self.name = self.repo if not self.subdir else f"{self.repo}/{self.subdir}"
        self.commit = ""              # filled in from the archive
        self._data: dict[str, bytes] = {}
        self._download(token or (os.getenv("GITHUB_TOKEN") if use_env_token else None))
        self.files = [RepoFile(p, len(d)) for p, d in sorted(self._data.items())]
        if not self.files:
            where = f" in {self.subdir}/" if self.subdir else ""
            raise RuntimeError(f"No readable text files found{where}.")

    def _download(self, token: str | None) -> None:
        ref = quote(self.ref, safe="")
        headers = {}
        if token:   # private repos need the API; this is still only one request
            url = f"{GITHUB_API}/repos/{self.owner}/{self.repo}/tarball/{ref}"
            headers["Authorization"] = f"Bearer {token}"
        else:
            url = f"https://codeload.github.com/{self.owner}/{self.repo}/tar.gz/{ref}"

        with requests.get(url, headers=headers, stream=True, timeout=REQUEST_TIMEOUT) as resp:
            if resp.status_code == 404:
                raise RuntimeError(
                    f"GitHub returned 404 for {self.owner}/{self.repo}. Check the URL and "
                    "branch. Private repos need GITHUB_TOKEN."
                )
            resp.raise_for_status()
            with tempfile.TemporaryFile() as tmp:
                size = 0
                for block in resp.iter_content(1 << 16):
                    size += len(block)
                    if size > MAX_ARCHIVE_BYTES:
                        raise RuntimeError(
                            f"Repo is too large (over {MAX_ARCHIVE_BYTES // 1_000_000} MB compressed).")
                    tmp.write(block)
                tmp.seek(0)
                self._read_archive(tmp)

    def _read_archive(self, fileobj) -> None:
        prefix = self.subdir + "/" if self.subdir else ""
        unpacked = 0
        with tarfile.open(fileobj=fileobj, mode="r:gz") as tar:
            for member in tar:
                unpacked += member.size
                if unpacked > MAX_UNPACKED_BYTES:   # also stops decompression bombs
                    raise RuntimeError("Repo is too large once unpacked.")
                if not member.isfile():             # skips folders and symlinks
                    continue
                path = member.name.partition("/")[2]   # drop the "repo-branch/" folder
                if not path.startswith(prefix):
                    continue
                path = path[len(prefix):]
                if path and not should_skip(path, member.size):
                    self._data[path] = tar.extractfile(member).read()
            # GitHub stores the commit hash in the archive header.
            commit = tar.pax_headers.get("comment", "")
        if re.fullmatch(r"[0-9a-f]{40}", commit):
            self.commit = commit

    def read(self, path: str) -> str | None:
        data = self._data.get(path)     # skipped files and secrets were never stored
        return None if data is None else decode(data, path)


# --------------------------------------------------------------------------- #
# Local folder
# --------------------------------------------------------------------------- #

class LocalRepo:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"Not a folder: {self.root}")
        self.name = self.root.name
        self.description = ""
        self.files = self._list_files()

    def _list_files(self) -> list[RepoFile]:
        files = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            # prune skipped folders in place so os.walk doesn't descend into them
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                full = Path(dirpath) / fn
                if full.is_symlink():
                    continue
                rel = full.relative_to(self.root).as_posix()
                size = full.stat().st_size
                if not should_skip(rel, size):
                    files.append(RepoFile(rel, size))
        return sorted(files, key=lambda f: f.path)

    def read(self, path: str) -> str | None:
        if should_skip(path):
            return None
        full = (self.root / path).resolve()
        if self.root not in full.parents:  # don't follow paths outside the repo
            return None
        return decode(full.read_bytes(), path)


def load_repo(source: str) -> GitHubRepo | LocalRepo:
    """Pick GitHubRepo or LocalRepo based on what `source` looks like."""
    if Path(source).expanduser().is_dir():
        return LocalRepo(source)
    return GitHubRepo(source)
