# Simple Chatbot with OpenRouter

A minimal chat interface to a large language model, provided in two forms:

- **`chatbot.py`** — a command-line chatbot that keeps a running conversation history and resends it to a model on OpenRouter with every turn.
- **`chatbot_guide.ipynb`** — a Jupyter notebook that walks through the same API call step by step, then explores how text is broken into tokens using `tiktoken`.

Both talk to [OpenRouter](https://openrouter.ai) through the OpenAI-compatible Python client, so you'll need an OpenRouter account and API key before either one will run.

## Prerequisites

- **uv** — the Python package/project manager used below to install dependencies and run the code. See [Installing uv](#installing-uv) if you don't have it.
- **An OpenRouter API key** — see [Getting an API key](#getting-an-openrouter-api-key).
- **Python** — uv downloads and manages an appropriate interpreter automatically, so a separate Python install isn't required. The notebook's saved metadata records it as last run on Python 3.12.12, so 3.12 is a reasonable target if you want to match that.
- **Jupyter** (only needed for the notebook) — installed as a project dependency in the setup step below.

## Installing uv

If `uv --version` doesn't already work in your terminal:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# or, if you already have pip
pip install uv
```

I believe these are the current install commands, but it's worth confirming against the official docs at https://docs.astral.sh/uv/getting-started/installation/ in case they've changed since.

## Getting an OpenRouter API key

1. Go to https://openrouter.ai and sign up or log in.
2. Create an API key from your account/settings area (I'm not fully certain of the exact current menu wording — look for something like "API Keys" or "Keys").
3. Copy the key somewhere safe; it goes into a `.env` file in the next step.

## Project setup

From inside this folder:

```bash
# Create a pyproject.toml here without touching the existing files
# (README.md, chatbot.py, chatbot_guide.ipynb are left as they are)
uv init --bare

# Add the packages both files need
uv add openai python-dotenv tiktoken jupyter ipykernel
```

`uv add` creates a virtual environment (`.venv/`) and a lockfile (`uv.lock`) the first time it runs, and installs everything into it — no manual venv creation or activation needed.

## Setting the API key (`.env` file)

Both `chatbot.py` and `chatbot_guide.ipynb` read the key from an environment variable called `OPENROUTER_API_KEY`, loaded from a `.env` file in this same folder.

Create a file named `.env` here containing:

```
OPENROUTER_API_KEY=your_key_here
```

Replace `your_key_here` with the key from the previous step. Don't commit `.env` to version control — add it to a `.gitignore` if you're using git.

## Running the chatbot script

```bash
uv run chatbot.py
```

This starts an interactive session in your terminal. Type a message and press Enter; type `quit` to exit. The script keeps the full conversation in memory and resends it every turn, so the model has context from earlier in the chat.

## Running the notebook

```bash
uv run jupyter lab
```

This opens Jupyter in your browser using the environment uv just set up, so `openai`, `dotenv`, and `tiktoken` should already be available in the default kernel. If the notebook can't find them, go to **Kernel → Change Kernel** and select the one matching this project's `.venv`. Open `chatbot_guide.ipynb` and run the cells top to bottom.

The notebook walks through, in order: sending a single message to the model, then exploring `tiktoken` — encoding a sentence into tokens, viewing the raw token IDs, and decoding them back to text.

## Notes and things worth double-checking

- **Model choice**: both files currently point at `nvidia/nemotron-3-super-120b-a12b:free` on OpenRouter. I'm not certain this model is still listed, still free, or has the same specs by the time you run this — check https://openrouter.ai/models and update the `MODEL` variable (in `chatbot.py`) or the `model=` argument (in the notebook) if it's changed.
- **Tokenizer mismatch**: the notebook uses `tiktoken`, which is built for OpenAI's own models. Since the chatbot actually talks to a different model via OpenRouter, the token counts `tiktoken` reports won't exactly match how that model tokenizes text — it's included to illustrate the general idea of tokenization, not as an exact count for this specific model.
- **Costs and limits**: even "free" tier models on OpenRouter can carry rate limits, and pricing/availability can change — worth checking OpenRouter's dashboard before heavy use.

## Quick reference

| Task | Command |
|---|---|
| Install/sync dependencies | `uv add openai python-dotenv tiktoken jupyter ipykernel` |
| Run the CLI chatbot | `uv run chatbot.py` |
| Launch the notebook | `uv run jupyter lab` |
| Add a new dependency later | `uv add <package-name>` |
