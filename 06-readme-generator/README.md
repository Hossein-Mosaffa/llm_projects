# README Generator

Point it at a GitHub repository or a local folder and it writes a draft `README.md` based on the code that is actually there. It works in two LLM steps: one model call picks the files that explain the project, and a second call reads them and writes the README. You can use it from the terminal or from a Gradio web UI.

<!-- TODO: add a screenshot or GIF of the Gradio UI here -->

## Features

- Works with GitHub URLs (`https://github.com/owner/repo`, `owner/repo`, or a subfolder such as `.../tree/main/some-folder`) and with local folders
- Two-step pipeline: file selection returns JSON, then the README is streamed
- Paths returned by the model are checked against the real file list, so invented paths are dropped
- Falls back to a built-in heuristic (manifests and entry points first) if the selection call fails or returns bad JSON
- Never reads or sends `.env` files, private keys or credential files; skips binaries, lock files and build folders
- Jupyter notebooks are reduced to their cell sources, without outputs
- Per-file and total character budgets keep the prompt within the model's context window
- The prompt tells the model not to invent features, commands or a license, and to leave `<!-- TODO -->` notes for missing information
- Rich terminal output with a live-rendered README, or a Gradio UI with preview, Markdown source and download

## Requirements

- [uv](https://docs.astral.sh/uv/)
- An [OpenRouter](https://openrouter.ai) API key
- Optional: a GitHub token, for private repos or more than 60 GitHub API requests per hour

## Installation

```bash
git clone https://github.com/Hossein-Mosaffa/readme-generator.git
cd readme-generator
uv sync
cp .env.example .env   # then add your OPENROUTER_API_KEY
```

## Configuration

Set these in `.env`:

| Variable | Required | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | yes | Key for OpenRouter |
| `OPENROUTER_MODEL` | no | Default model id (otherwise a free Nemotron model is used) |
| `GITHUB_TOKEN` | no | Access to private repos and a higher GitHub API rate limit |

Free models on OpenRouter come and go. If the default stops working, pick another model id from the OpenRouter model list and pass it with `--model` or set `OPENROUTER_MODEL`.

## Usage

Command line:

```bash
uv run main.py https://github.com/owner/repo
uv run main.py owner/repo --max-files 8 -o docs/README.draft.md
uv run main.py ../my-local-project --model openai/gpt-4o-mini
uv run main.py owner/repo --no-llm-select     # skip the selection call
```

The result is saved to `README.generated.md` by default. The tool refuses to overwrite an existing `README.md` unless you pass `--force`.

Web UI:

```bash
uv run app.py
```

Then open the local URL that Gradio prints. The UI can read local folders, so don't run it with `share=True` on a machine with files you don't want exposed.

Tests (no network or API key needed):

```bash
uv run pytest
```

## Project structure

```
main.py        command-line interface (argparse + Rich)
app.py         Gradio web interface
sources.py     loads files from GitHub or a local folder and filters out secrets and noise
llm.py         file selection (JSON + validation + fallback) and streaming README generation
prompts.py     system and user prompts for both steps
tests/         unit tests for parsing, filtering, budgets and JSON handling
```

## How it works

1. `sources.py` lists the repository's files through the GitHub REST API (or `os.walk` for a local folder) and drops anything in `node_modules`, lock files, binaries, oversized files and anything that could hold secrets.
2. If there are more files than `--max-files`, the model gets the file list with sizes and returns `{"files": [...]}`. Unknown paths are discarded. If parsing fails, the heuristic chooses instead.
3. The chosen files are read and trimmed to fit the character budget.
4. The model gets the full file list plus the selected contents and streams back the README.

## Limitations

- Only the selected files are read, so features that live in other files can be missed. Always review the draft.
- GitHub `/tree/` URLs with a slash in the branch name are not supported.
- On very large repositories GitHub may truncate the file tree; the tool warns when that happens.
