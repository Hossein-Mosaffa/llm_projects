# llm_projects  
A structured, day‑by‑day collection of projects and exercises from Ed Donner’s LLM Engineering course. Each day focuses on one core topic (prompt engineering, RAG, agents, fine‑tuning, evaluation, deployment, etc.) with working code and notes.

## Features
- Command‑line chatbot that maintains full conversation history and talks to OpenRouter via the OpenAI‑compatible client (`chatbot.py`).
- Jupyter notebook (`chatbot_guide.ipynb`) that demonstrates the API and tokenization with `tiktoken`.
- CLI website summarizer that extracts page text and generates a neutral summary using OpenRouter (`02-web-summarizer/main.py`).
- Gradio web UI for the summarizer (`03-web-summarizer-gradio/main.py`).
- Gradio streaming chatbot interface (`04-gradio-chatbot/main.py`).
- Academic opportunity finder that scrapes listings, ranks them by keyword matching, optionally reranks with an LLM, and displays results in a Gradio table with CSV export (`05-job-finder-ai/app.py`).

## Requirements
- Python ≥ 3.12 (specified in `01-chat-bot/pyproject.toml`).
- `uv` (Python package manager) – see installation instructions below.
- An **OpenRouter API key** (environment variable `OPENROUTER_API_KEY`).
- Playwright browser dependencies for scraping (Chromium).

### Environment variables read by the code
- `OPENROUTER_API_KEY` – OpenRouter API key used by all projects.

### Packages (as declared in the repository’s `pyproject.toml` / `requirements.txt` files)
- `openai`  
- `python-dotenv`  
- `tiktoken`  
- `jupyter`  
- `ipykernel`  
- `rich`  
- `gradio`  
- `pandas`  
- `playwright`  

Playwright browsers must be installed separately (`uv run playwright install chromium`).

## Installation
1. **Install `uv`** (if not already present):  

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **Create a project directory and copy the repository files** (including the root `README.md`).  

3. **Initialize the uv project**:  

   ```bash
   uv init
   ```

4. **Add required Python packages** (run from the repository root):  

   ```bash
   uv add openai python-dotenv rich gradio pandas playwright jupyter ipykernel
   ```

5. **Install Playwright browsers**:  

   ```bash
   uv run playwright install chromium
   ```

6. **Create a `.env` file** in the repository root and add the OpenRouter API key:  

   ```env
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   ```

   (Do not commit this file.)

## Configuration
- The only configuration required is the `OPENROUTER_API_KEY` environment variable, which all projects read from a `.env` file (or the process environment).

## Usage
### Chatbot (command‑line)
```bash
uv run 01-chat-bot/chatbot.py
```
Type messages and press **Enter**; type `quit` to exit. The full conversation history is sent to the model on each turn.

### Web summarizer (CLI)
```bash
uv run 02-web-summarizer/main.py https://example.com/some-page
```
If no URL is provided, it uses a default page.

### Web summarizer (Gradio UI)
```bash
uv run 03-web-summarizer-gradio/main.py
```
Enter a URL, optional focus text, and click **Summarize**.

### Streaming chatbot (Gradio)
```bash
uv run 04-gradio-chatbot/main.py
```
Use the web UI to chat; responses stream token‑by‑token.

### Academic opportunity finder
```bash
uv run 05-job-finder-ai/app.py
```
Select sources, enter skills/target field/keywords, and click **Find opportunities**. Results appear in a table and can be downloaded as CSV.

## Project structure (annotated)
```
llm_projects/
├── 01-chat-bot/
│   ├── chatbot.py                # CLI chatbot implementation
│   ├── chatbot_guide.ipynb       # Jupyter notebook with examples
│   ├── pyproject.toml            # Project metadata and dependencies
│   └── README.md                 # Project‑specific README
├── 02-web-summarizer/
│   ├── content_extractor.py      # HTML‑page text extraction
│   ├── main.py                   # CLI entry point
│   ├── pyproject.toml            # Project metadata
│   └── README.md                 # Project‑specific README
├── 03-web-summarizer-gradio/
│   ├── content_extractor.py      # Re‑used extraction logic
│   ├── main.py                   # Gradio UI entry point
│   ├── pyproject.toml            # Project metadata
│   └── README.md                 # Project‑specific README
├── 04-gradio-chatbot/
│   ├── main.py                   # Gradio streaming chatbot UI
│   └── README.md                 # Project‑specific README
├── 05-job-finder-ai/
│   ├── app.py                    # Gradio interface and workflow
│   ├── scraper.py                # Playwright collectors for each source
│   ├── ranker.py                 # Local keyword‑based ranking
│   ├── llm_ranker.py             # Optional LLM semantic reranking
│   ├── inspect_page.py           # Debugging helper (Playwright)
│   ├── pyproject.toml            # Project metadata
│   ├── requirements.txt          # Additional pip requirements
│   └── README.md                 # Project‑specific README
└── README.md                     # Repository‑wide overview (this file)
```

## How it works
- **Chatbot** – Keeps a list of messages (`user` and `assistant`) in memory; each turn sends the entire list to OpenRouter, receives a response, appends the assistant reply, and repeats until `quit`.
- **Web summarizer** – `content_extractor.py` fetches a page (via Playwright or requests) and returns clean text. `main.py` builds a system prompt and a user prompt containing the extracted text, then calls OpenRouter (`client.chat.completions.create`) to obtain a neutral summary rendered with Rich.
- **Gradio summarizer** – Same extraction and LLM call as the CLI version, but wrapped in a Gradio interface (`03-web-summarizer-gradio/main.py`). The UI shows a progress spinner while the page loads and the model responds.
- **Streaming chatbot** – `04-gradio-chatbot/main.py` uses Gradio’s `ChatInterface` with a generator (`respond`) that yields partial assistant text as it is streamed from OpenRouter.
- **Job finder** – `scraper.py` uses Playwright to collect listings from selected sources. `ranker.py` performs fast keyword matching; `llm_ranker.py` optionally sends a bounded set of candidates to OpenRouter for semantic relevance scoring. Results are displayed in a Gradio `Dataframe` and optionally exported to CSV.

## Limitations / notes
- The model identifier `nvidia/nemotron-3-super-120b-a12b:free` may change; verify availability on OpenRouter before heavy use.
- `tiktoken` token counts shown in the notebook do not match the tokenization of the model used by the chatbot (different model, different tokenizer).
- “Free” tier models can have rate limits and pricing changes; check OpenRouter’s current policy.
- Scraping relies on Playwright selectors that may break if source websites change; use `headless=False` to inspect and update selectors in `scraper.py`.
- The LLM reranking step requires a valid `OPENROUTER_API_KEY`; if missing, the app falls back to keyword ranking.
- Results link to external sites; always verify deadlines, eligibility, and funding on the original page.
- Respect each source’s robots.txt, terms of service, and rate‑limit policies when running the scraper.

<!-- TODO: add license -->
