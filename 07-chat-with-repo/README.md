# Chat with a Repo

Ask questions about any GitHub repository or local codebase and get answers that cite the exact files and lines they come from, with clickable links to GitHub. It's a RAG (retrieval-augmented generation) system built for code: it splits files along functions and classes rather than fixed character counts, and combines vector search with keyword search so it finds code both by meaning and by exact name.

![Demo](demo.gif)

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
- A [NanoGPT](https://nano-gpt.com) API key for the chat model
- An [OpenRouter](https://openrouter.ai) API key for the embeddings (not needed if you run embeddings locally)
- Optional: a GitHub token for private repos or more than 60 GitHub API requests per hour

## Setup

```bash
cd 07-chat-with-repo
uv sync
cp .env.example .env      # then add NANOGPT_API_KEY and OPENROUTER_API_KEY
```

| Variable | Default | Purpose |
|---|---|---|
| `NANOGPT_API_KEY` | (required) | Chat model |
| `OPENROUTER_API_KEY` | (required unless `EMBEDDING_BACKEND=local`) | Embeddings |
| `CHAT_MODEL` | `openai/gpt-4o-mini` | NanoGPT model that rewrites questions and writes answers |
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
uv run eval/run_eval.py --repo ..                    # all three modes
uv run eval/run_eval.py --repo .. --verbose          # rank for every question
uv run eval/run_eval.py --repo .. --modes keyword    # no embeddings needed
```

`--repo ..` reads your local copy. Without it, the files are fetched from GitHub, which can use up the 60 requests per hour allowed without a token. The question file is left out of the index, since it would match every question word for word. The evaluation index is rebuilt in memory on each run.

| Mode | MRR | Hit@5 |
|---|---|---|
| Keyword (BM25) | 0.53 | 73% |
| Vector | 0.49 | 73% |
| Hybrid | 0.53 | 80% |

Hybrid search puts a correct chunk in the top 5 for 12 of the 15 questions, against 11 for keyword or vector search alone. Its MRR is the same as keyword search. With only 15 questions, a difference of one is small, so treat these scores as a rough check rather than a benchmark.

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
chat.py          NanoGPT client, query rewriting, prompt with numbered excerpts, cited answers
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
