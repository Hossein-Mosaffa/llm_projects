# Web Summarizer

Paste a URL and get a summary of the page: a title, an overall summary and key points ordered by importance. It handles JavaScript-heavy pages by loading them in a real headless Chrome browser before extracting the text.

![Web Summarizer demo](demo.gif)

## Features

- Gradio web UI with an optional **Focus** field (for example "key data points" or "action items")
- Selenium + headless Chrome renders the page, and Beautiful Soup strips navigation, headers, footers and scripts
- The prompt keeps the summary faithful to the page: no outside facts, numbers reproduced exactly, and a clear message when the page has too little content to summarize
- Pages in other languages are summarized in English
- Clear error messages when a page can't be loaded or has no readable text

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Google Chrome or Chromium (Selenium downloads a matching driver automatically)
- An [OpenRouter](https://openrouter.ai) API key

## Setup

```bash
cd 01-web-summarizer-gradio
uv sync
echo "OPENROUTER_API_KEY=your_key_here" > .env
```

## Usage

```bash
uv run main.py
```

Open the local URL that Gradio prints, paste a URL and click **Summarize**.

## Project structure

```
main.py               Gradio UI, prompt and OpenRouter call
content_extractor.py  Loads the page in headless Chrome and returns clean text
```

## Notes

- The model is set to `openrouter/free`, which routes to an available free model. Free models can be rate-limited; change `MODEL` in `main.py` to use another one.
- Some sites block automated browsers or require a login, so extraction can fail on them.
