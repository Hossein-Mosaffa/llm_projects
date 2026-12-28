"""Build a searchable index of a repository and search it.

Search is hybrid:
- vector search (Chroma) finds code by meaning: "where are secrets filtered?" finds `is_secret`
- BM25 keyword search finds exact identifiers: "select_files" finds `select_files`
The two ranked lists are merged with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from chunker import Chunk, chunk_file

INDEX_DIR = Path(__file__).parent / ".index"
# Guard against accidentally indexing a huge monorepo. Lower on a Space, which embeds on its CPU.
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "1500" if os.getenv("SPACE_ID") else "5000"))
CANDIDATES = 20           # results taken from each search before fusion
RRF_K = 60                # standard constant from the RRF paper


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def repo_key(repo) -> str:
    """Identifies a repo source. GitHub repos include the commit, so new commits get a
    new index and saved line numbers always match the code they link to."""
    if hasattr(repo, "owner"):
        sub = f"/{repo.subdir}" if repo.subdir else ""
        return f"github:{repo.owner}/{repo.repo}@{repo.commit or repo.ref}{sub}"
    return f"local:{repo.root}"


def link_base(repo) -> str:
    """URL prefix for linking to a file on GitHub, or '' for local folders."""
    if not hasattr(repo, "owner"):
        return ""
    sub = f"{repo.subdir}/" if repo.subdir else ""
    return f"https://github.com/{repo.owner}/{repo.repo}/blob/{repo.commit or repo.ref}/{sub}"


def collection_name(key: str, embedder_name: str) -> str:
    # Chroma names: 3-63 chars of [a-zA-Z0-9._-]. A hash keeps them unique and valid.
    digest = hashlib.sha1(f"{key}|{embedder_name}".encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", key.split(":", 1)[-1]).strip("-")[:40] or "repo"
    return f"{slug}-{digest}"


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def tokenize(text: str) -> list[str]:
    """Tokens for BM25. Identifiers are kept whole and also split into parts,
    so `select_files`, `selectFiles` and "select files" all match each other."""
    tokens = []
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text):
        lower = word.lower()
        tokens.append(lower)
        parts = [p.lower() for p in re.split(r"_+", _CAMEL.sub("_", word)) if p]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(id) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    found_by: str       # "vector", "keyword" or "both"


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #

class RepoIndex:
    def __init__(self, collection, name: str, link: str):
        self.collection = collection
        self.name = name
        self.link = link
        data = collection.get(include=["documents", "metadatas"])
        self.ids: list[str] = data["ids"]
        self.chunks: dict[str, Chunk] = {
            cid: Chunk(m["path"], m["start"], m["end"], doc, m.get("symbol", ""),
                       m.get("kind", "text"), m.get("context", ""))
            for cid, doc, m in zip(data["ids"], data["documents"], data["metadatas"])
        }
        self.bm25 = BM25Okapi([tokenize(self.chunks[i].embed_text) for i in self.ids]) if self.ids else None

    def __len__(self) -> int:
        return len(self.ids)

    def url(self, chunk: Chunk) -> str:
        return f"{self.link}{chunk.path}#L{chunk.start}-L{chunk.end}" if self.link else ""

    def search(self, query: str, embedder, k: int = 8, mode: str = "hybrid") -> list[Hit]:
        """mode: 'hybrid', 'vector' or 'keyword'."""
        if not self.ids:
            return []
        n = min(CANDIDATES, len(self.ids))
        vector_ids, keyword_ids = [], []
        if mode in ("hybrid", "vector"):
            q = embedder.embed([query])[0]
            vector_ids = self.collection.query(query_embeddings=[q], n_results=n)["ids"][0]
        if mode in ("hybrid", "keyword"):
            scores = self.bm25.get_scores(tokenize(query))
            order = sorted(range(len(self.ids)), key=lambda i: scores[i], reverse=True)
            keyword_ids = [self.ids[i] for i in order[:n] if scores[i] > 0]

        fused = rrf([r for r in (vector_ids, keyword_ids) if r])
        hits = []
        for cid, score in fused[:k]:
            found = ("both" if cid in vector_ids and cid in keyword_ids
                     else "vector" if cid in vector_ids else "keyword")
            hits.append(Hit(self.chunks[cid], score, found))
        return hits


def _client() -> chromadb.ClientAPI:
    INDEX_DIR.mkdir(exist_ok=True)
    return chromadb.PersistentClient(path=str(INDEX_DIR))


def build_index(repo, embedder, rebuild: bool = False,
                log: Callable[[str], None] = print, client=None) -> RepoIndex:
    """Chunk, embed and store a repo. Reuses an existing index unless rebuild=True."""
    client = client or _client()
    key = repo_key(repo)
    name = collection_name(key, embedder.name)

    if not rebuild:
        try:
            existing = client.get_collection(name)
            if existing.count():
                log(f"Using saved index ({existing.count()} chunks). Use rebuild to refresh it.")
                return RepoIndex(existing, repo.name, link_base(repo))
        except Exception:
            pass  # not indexed yet

    try:
        client.delete_collection(name)
    except Exception:
        pass
    collection = client.create_collection(
        name, embedding_function=None,  # we pass our own vectors
        metadata={"hnsw:space": "cosine", "repo": key, "embedder": embedder.name},
    )

    chunks: list[Chunk] = []
    for i, f in enumerate(repo.files, 1):
        try:
            text = repo.read(f.path)
        except Exception as e:
            log(f"skipped {f.path}: {e}")
            continue
        if text:
            chunks.extend(chunk_file(f.path, text))
        if i % 25 == 0:
            log(f"read {i}/{len(repo.files)} files")
    if not chunks:
        raise RuntimeError("No text found to index.")
    if len(chunks) > MAX_CHUNKS:
        log(f"Repo has {len(chunks)} chunks; indexing the first {MAX_CHUNKS}.")
        chunks = chunks[:MAX_CHUNKS]

    log(f"Embedding {len(chunks)} chunks from {len(repo.files)} files with {embedder.name}...")
    step = 256
    try:
        for s in range(0, len(chunks), step):
            batch = chunks[s:s + step]
            collection.add(
                ids=[f"{s + j}:{c.id}" for j, c in enumerate(batch)],
                embeddings=embedder.embed([c.embed_text for c in batch]),
                documents=[c.text for c in batch],
                metadatas=[{"path": c.path, "start": c.start, "end": c.end, "symbol": c.symbol,
                            "kind": c.kind, "context": c.context} for c in batch],
            )
            log(f"embedded {min(s + step, len(chunks))}/{len(chunks)}")
    except BaseException:
        # Don't leave a half-built index behind; it would be reused next time.
        client.delete_collection(name)
        raise
    return RepoIndex(collection, repo.name, link_base(repo))
