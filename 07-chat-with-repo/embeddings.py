"""Turn text into vectors.

Two backends, chosen with EMBEDDING_BACKEND in .env:
- "openrouter" (default locally): an embedding model through OpenRouter's OpenAI-compatible API.
  Nothing to download; costs a fraction of a cent for a typical repo.
- "local" (default on a Hugging Face Space): a sentence-transformers model on the CPU. Free,
  but downloads the model the first time. Install with: uv sync --extra local
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv(override=True)

BATCH_SIZE = 64
MAX_INPUT_CHARS = 8_000   # keeps each input well under typical 8k-token limits


class OpenRouterEmbedder:
    def __init__(self, model: str | None = None):
        from openai import OpenAI
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is missing. Add it to .env.")
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
        self.model = model or os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
        self.name = f"openrouter:{self.model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = [t[:MAX_INPUT_CHARS] for t in texts[i:i + BATCH_SIZE]]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            if not resp.data:
                raise RuntimeError(f"{self.model} returned no embeddings.")
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return vectors


class LocalEmbedder:
    def __init__(self, model: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError("Local embeddings need: uv sync --extra local") from e
        self.model_name = model or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        # ZeroGPU pretends a GPU is always there, but it only works inside @spaces.GPU
        # functions, so on a Space the CPU has to be chosen explicitly.
        device = "cpu" if os.getenv("SPACE_ID") else None
        self.model = SentenceTransformer(self.model_name, device=device)
        self.name = f"local:{self.model_name}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode([t[:MAX_INPUT_CHARS] for t in texts], batch_size=BATCH_SIZE,
                                 normalize_embeddings=True, show_progress_bar=False)
        return vecs.tolist()


def make_embedder():
    default = "local" if os.getenv("SPACE_ID") else "openrouter"
    backend = os.getenv("EMBEDDING_BACKEND", default).lower()
    if backend == "local":
        return LocalEmbedder()
    if backend == "openrouter":
        return OpenRouterEmbedder()
    raise ValueError("EMBEDDING_BACKEND must be 'openrouter' or 'local'")
