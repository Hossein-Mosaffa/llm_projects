# Chat with a Repo

Ask questions about any GitHub repository or local codebase and get answers that cite the exact files and lines they come from, with clickable links to GitHub. It's a RAG (retrieval-augmented generation) system built for code: it splits files along functions and classes rather than fixed character counts, and combines vector search with keyword search so it finds code both by meaning and by exact name.

<!-- TODO: add demo.gif here -->

## Features

- **Code-aware chunking:** Python is split by function and class using the `ast` module. Decorators stay attached, large classes are split per method with the `class` line kept as context, and module-level code gets its own chunks. Markdown is split by headings; other files use overlapping line windows.
- **Hybrid retrieval:** vector search (Chroma) and BM25 keyword search, merged with Reciprocal Rank Fusion. Identifiers are tokenized so `select_files`, `selectFiles` and "select files" all match.
- **Follow-up questions:** questions like "where is it called?" are rewritten into standalone search queries using the conversation history.
- **Cited answers:** the model answers only from the retrieved code and cites excerpts as [1], [2]. The sources list links to the exact lines on GitHub and marks excerpts that weren't used.
- **Saved indexes:** each repo is indexed once and stored in `.index/`. A failed build is removed instead of being reused half-finished.
- **Safe by default:** `.env` files, private keys and credential files are never read, embedded or sent anywhere. Binaries, lock files and build folders are skipped.
- **Retrieval evaluation:** a script scores vector, keyword and hybrid search on a hand-written question set (MRR and Hit@5).
- **CLI and Gradio UI**, plus offline unit tests.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- An [OpenRouter](https://openrouter.ai) API key (used for both the chat model and the embeddings)
- Optional: a GitHub token for private repos or more than 60 GitHub API requests per hour

## Setup

```bash
cd 07-chat-with-repo
uv sync
cp .env.example .env      # then add your OPENROUTER_API_KEY
```

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | (required) | Chat model and embeddings |
| `CHAT_MODEL` | `openai/gpt-4o-mini` | Model that rewrites questions and writes answers |
| `EMBEDDING_BACKEND` | `openrouter` | `openrouter`, or `local` for a model on your own CPU |
| `EMBEDDING_MODEL` | `openai/text-embedding-3-small` | Embedding model (`all-MiniLM-L6-v2` is the local default) |
| `GITHUB_TOKEN` | (none) | Private repos, higher GitHub rate limit |

Embedding through OpenRouter means nothing has to be downloaded. To run embeddings locally for free instead, install the extra dependencies (this pulls in PyTorch and downloads the model from Hugging Face on first use):

```bash
uv sync --extra local
# and set EMBEDDING_BACKEND=local in .env
```

## Usage

Web UI:

```bash
uv run app.py
```

Enter a repo, click **Index**, then ask questions.

Terminal:

```bash
uv run main.py https://github.com/owner/repo           # interactive chat
uv run main.py ../my-project --rebuild                 # local folder, fresh index
uv run main.py owner/repo -q "How is authentication handled?"
```

Changing the embedding model creates a separate index, because vectors from different models can't be compared.

## Evaluation

`eval/questions.json` holds 15 questions about this repository's sibling projects, each with the file (and, where it matters, the function) that answers it. The script indexes the repo and reports, for each search mode, the MRR (1 if the right chunk ranks first, 1/2 if second, and so on) and Hit@5:

```bash
uv run eval/run_eval.py                    # all three modes
uv run eval/run_eval.py --verbose          # rank for every question
uv run eval/run_eval.py --modes keyword    # no embeddings needed
```

| Mode | MRR | Hit@5 |
|---|---|---|
| Keyword (BM25) | 0.54 | 73% |
| Vector | <!-- TODO --> | |
| Hybrid | <!-- TODO --> | |

Keyword search misses questions worded differently from the code, such as "pages that need JavaScript" for a Selenium function; vector search is meant to catch those.

## Tests

```bash
uv run pytest
```

The tests use a fake embedder and an in-memory Chroma database, so they need no API key or network. They cover chunking (decorators, class splitting, long functions, syntax errors, Markdown code fences), identifier tokenization, rank fusion, secret filtering, saved-index reuse, cleanup after a failed build, and the formatting of citations.

## Project structure

```
main.py          terminal chat
app.py           Gradio UI
chunker.py       splits files into function, class, section or line-window chunks
embeddings.py    OpenRouter or local sentence-transformers embeddings
index.py         Chroma vector store, BM25, Reciprocal Rank Fusion, saved indexes
chat.py          query rewriting, prompt with numbered excerpts, cited answers
sources.py       loads files from GitHub or a local folder, filters secrets and noise
eval/            retrieval evaluation (questions + script)
tests/           offline unit tests
```

## How it works

1. **Load:** files are listed from the GitHub API or a local folder; secrets, binaries and generated files are filtered out.
2. **Chunk:** each file is split along its structure. Each chunk records its path, line range and symbol name, and is embedded together with a short header such as `File: llm.py / Function: select_files`, which helps retrieval.
3. **Index:** chunks are embedded and stored in Chroma; a BM25 index is built over the same chunks.
4. **Ask:** a follow-up question is rewritten into a standalone query. Vector and keyword search each return 20 candidates, Reciprocal Rank Fusion merges them, and the top 8 go to the model as numbered excerpts.
5. **Answer:** the model answers from the excerpts only, citing them by number, and the sources are listed with links to the exact lines.

## Limitations

- Only Python and Markdown get structure-aware chunking; other languages use line windows.
- The index is not updated automatically when the repo changes; use `--rebuild` (or tick **Rebuild index**).
- Very large repos are capped at 5,000 chunks.
