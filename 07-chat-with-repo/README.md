# Chat with a Repo

Ask questions about any GitHub repository or local codebase and get answers that cite the exact files and lines they come from, with clickable links to GitHub. It's a RAG (retrieval-augmented generation) system built for code: it splits files along functions and classes rather than fixed character counts, and combines vector search with keyword search so it finds code both by meaning and by exact name.

**[Try it on Hugging Face Spaces](https://huggingface.co/spaces/Hossein-Mosaffa/chat-with-repo)**, no API key needed.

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
- Optional: a GitHub token, only for private repos

## Setup

```bash
cd 07-chat-with-repo
uv sync
cp .env.example .env      # then add NANOGPT_API_KEY and OPENROUTER_API_KEY
```

| Variable | Default | Purpose |
|---|---|---|
| `NANOGPT_API_KEY` | (required unless `CHAT_BACKEND=hf`) | Chat model |
| `OPENROUTER_API_KEY` | (required unless `EMBEDDING_BACKEND=local`) | Embeddings |
| `CHAT_BACKEND` | `nanogpt` | `nanogpt`, or `hf` for an open model on your own machine |
| `HF_CHAT_MODEL` | `Qwen/Qwen2.5-Coder-7B-Instruct` | Model used when `CHAT_BACKEND=hf` |
| `CHAT_MODEL` | `openai/gpt-4o-mini` | NanoGPT model that rewrites questions and writes answers |
| `EMBEDDING_BACKEND` | `openrouter` | `openrouter`, or `local` for a model on your own CPU |
| `EMBEDDING_MODEL` | `openai/text-embedding-3-small` | Embedding model (`all-MiniLM-L6-v2` is the local default) |
| `GITHUB_TOKEN` | (none) | Private repos |
| `MAX_CHUNKS` | `5000` | Most chunks indexed per repo |

Embedding through OpenRouter means nothing has to be downloaded. To run embeddings locally for free instead, install the extra dependencies (this pulls in PyTorch and downloads the model from Hugging Face on first use):

```bash
uv sync --extra local
# and set EMBEDDING_BACKEND=local in .env
```

The same extra lets you set `CHAT_BACKEND=hf` and use no API at all. The default model is about 15 GB, so that needs a GPU to be practical.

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

`--repo ..` reads your local copy; without it, the repo is downloaded from GitHub. The question file is left out of the index, since it would match every question word for word. The evaluation index is rebuilt in memory on each run.

| Mode | MRR | Hit@5 |
|---|---|---|
| Keyword (BM25) | 0.53 | 73% |
| Vector | 0.49 | 73% |
| Hybrid | 0.53 | 80% |

Hybrid search puts a correct chunk in the top 5 for 12 of the 15 questions, against 11 for keyword or vector search alone. Its MRR is the same as keyword search. With only 15 questions, a difference of one is small, so treat these scores as a rough check rather than a benchmark.

## Deploy to Hugging Face Spaces

The Space needs no API keys. It runs [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) for answers on ZeroGPU, and `all-MiniLM-L6-v2` for embeddings on the CPU. As of December 2026, a free Hugging Face account can host two ZeroGPU Spaces if its email is verified and it is more than 30 days old.

```bash
uv run hf auth login                              # token with write access
uv run space/deploy.py <username>/chat-with-repo  # add --private to hide it
```

Run the second command again to publish changes. Only the files the app needs are uploaded, never `.env`.

A Space differs from a local run in a few ways:

- It accepts GitHub URLs only, ignores `GITHUB_TOKEN`, and keeps each visitor's repo separate.
- Repos are capped at 1,500 chunks, because embedding on the CPU is slow.
- Follow-up questions are searched together with the previous question instead of being rewritten by the model, which saves the visitor's daily GPU time.
- The evaluation scores above were measured with the default API embeddings, not the Space's model.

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
local_llm.py     open Hugging Face chat model, used on the Space
sources.py       loads files from GitHub or a local folder, filters secrets and noise
space/           Hugging Face Space config and deploy script
eval/            retrieval evaluation (questions + script)
tests/           offline unit tests
```

## How it works

1. **Load:** a GitHub repo is downloaded as one archive, so GitHub's limit of 60 API requests per hour isn't a problem. Local folders are read directly. In both cases, secrets, binaries and generated files are filtered out.
2. **Chunk:** each file is split along its structure. Each chunk records its path, line range and symbol name, and is embedded together with a short header such as `File: llm.py / Function: select_files`, which helps retrieval.
3. **Index:** chunks are embedded and stored in Chroma; a BM25 index is built over the same chunks.
4. **Ask:** a follow-up question is rewritten into a standalone query. Vector and keyword search each return 20 candidates, Reciprocal Rank Fusion merges them, and the top 8 go to the model as numbered excerpts.
5. **Answer:** the model answers from the excerpts only, citing them by number, and the sources are listed with links to the exact lines.

## Limitations

- Only Python and Markdown get structure-aware chunking; other languages use line windows.
- A GitHub repo is indexed again when it has new commits. The index of a local folder is not updated automatically; use `--rebuild` (or tick **Rebuild index**).
- Old indexes stay on disk. Delete the `.index/` folder to clear them.
- Answers can misread the code they cite, especially with small models. Check the linked lines for anything important.
- Very large repos are capped at 5,000 chunks.
