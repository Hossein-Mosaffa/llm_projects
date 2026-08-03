# Website Summarizer

A command-line tool that extracts readable text from a web page—including many JavaScript-rendered pages—and produces a source-faithful AI summary using an OpenRouter model.

The project has two components:

- `main.py`: The command-line application. It extracts a URL's content, sends it to OpenRouter, and displays the result in a formatted terminal interface.
- `content_extractor.py`: A Selenium and Beautiful Soup based content extractor. It renders pages in Chrome/Chromium, removes common page boilerplate, and returns clean text.

## Features

- Summarizes a website from the terminal
- Supports many JavaScript-heavy pages and single-page applications
- Removes common non-content elements such as navigation, headers, footers, scripts, and styles
- Uses an OpenAI-compatible OpenRouter API endpoint
- Shows formatted output and clear errors with Rich
- Supports direct reuse of the content extractor in other Python projects

## Prerequisites

Before running the project, install or prepare the following:

- Python 3.10 or newer is recommended
- [`uv`](https://docs.astral.sh/uv/) for Python dependency and environment management
- Google Chrome or Chromium installed locally
- An OpenRouter account and API key
- Internet access for:
  - Loading target websites
  - Selenium Manager / ChromeDriver setup when required
  - Calling the OpenRouter API

> **Important:** This project uses Selenium with Chrome/Chromium. Ensure that Chrome or Chromium can run on your system. On headless Linux servers, you may need additional system libraries required by Chromium.

## Install `uv`

### Linux and macOS

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart your shell, or reload its configuration file, then verify:

```bash
uv --version
```

### Windows PowerShell

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

`uv` is a Python package and project manager. It can initialize projects, create the virtual environment, resolve dependencies, and run commands in the correct project environment. [uv documentation](https://docs.astral.sh/uv/)

## Project Setup

Clone or download the project, then enter its directory:

```bash
cd website-summarizer
```

Initialize the directory as a `uv` project if it does not already contain a `pyproject.toml` file:

```bash
uv init
```

Add the required Python packages:

```bash
uv add openai python-dotenv rich selenium beautifulsoup4
```

This creates or updates:

- `pyproject.toml`: Declares the project and its dependencies
- `uv.lock`: Locks resolved dependency versions for reproducible installations
- `.venv/`: The virtual environment managed by `uv`

## Configure OpenRouter

The application reads its API key from an environment variable named `OPENROUTER_API_KEY`.

Create a `.env` file in the project root:

```bash
touch .env
```

Add your API key:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Get an API key from:

```text
https://openrouter.ai/keys
```

Do not commit `.env` to Git. Add it to `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
```

The OpenRouter key is required because `main.py` exits early when `OPENROUTER_API_KEY` is missing.

## Run the Summarizer

Pass the URL to summarize as the first command-line argument:

```bash
uv run python main.py "https://example.com"
```

For example:

```bash
uv run python main.py "https://www.python.org/"
```

The program will:

1. Open the URL through Selenium and wait for the page to render.
2. Extract visible text and remove common boilerplate content.
3. Send the extracted text to the configured OpenRouter model.
4. Print the generated summary in the terminal.

If no URL is supplied, `main.py` uses its built-in default URL:

```bash
uv run python main.py
```

## Model Configuration

The default model is defined in `main.py`:

```python
MODEL = "nvidia/nemotron-3-super-120b-a12b:free"
```

You can change it to another model available through OpenRouter:

```python
MODEL = "openai/gpt-4o-mini"
```

Before changing the model, verify that:

- The model identifier is valid in OpenRouter.
- Your OpenRouter account has access to it.
- The model's pricing and rate limits fit your use case.

## Use the Extractor Directly

You can use `content_extractor.py` independently, without calling an LLM.

### From the command line

```bash
uv run python content_extractor.py "https://example.com"
```

It prints a JSON object containing fields similar to:

```json
{
  "url": "https://example.com",
  "title": "Example Domain",
  "text": "Extracted readable page content...",
  "success": true,
  "error": null
}
```

### From Python

Import the extractor into another script:

```python
from content_extractor import extract_content

result = extract_content(
    "https://example.com",
    wait_timeout=30,
    extra_wait=2.0,
    headless=True,
)

if result["success"]:
    print(result["title"])
    print(result["text"])
else:
    print(f"Extraction failed: {result['error']}")
```

> **Note:** Confirm the exact import and function names in your local file. The provided files appear to use an import similar to `from contentextractor import extractcontent`, while the attached extractor file is named `content_extractor.py`. Python module names and imports must match exactly.

If your file is named `content_extractor.py`, the import should normally be:

```python
from content_extractor import extract_content
```

If the actual function is named `extractcontent`, use:

```python
from content_extractor import extractcontent
```

## Extractor Options

The extractor accepts configuration parameters for sites that load slowly or render content asynchronously:

```python
result = extract_content(
    url="https://example.com",
    wait_selector="main",
    wait_timeout=30,
    extra_wait=2.0,
    headless=True,
    max_chars=50000,
)
```

| Option | Description |
|---|---|
| `url` | The page URL to fetch |
| `wait_selector` | Optional CSS selector to wait for before extraction, such as `main` or `.article-content` |
| `wait_timeout` | Maximum time in seconds to wait for the page or selector |
| `extra_wait` | Additional time in seconds for JavaScript content to render |
| `headless` | Run Chrome without a visible browser window; set to `False` when debugging |
| `max_chars` | Optionally limit the extracted text length before sending it to an LLM |

For difficult sites, try a specific selector and a longer wait:

```python
result = extract_content(
    "https://example.com",
    wait_selector="main",
    wait_timeout=45,
    extra_wait=5.0,
    headless=False,
)
```

Using `headless=False` opens Chrome visibly, which can help diagnose loading, login, anti-bot, or selector problems.

## Expected Project Structure

```text
website-summarizer/
├── main.py
├── content_extractor.py
├── .env
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Troubleshooting

### `OPENROUTER_API_KEY was not found`

Create `.env` in the same directory as `main.py`:

```env
OPENROUTER_API_KEY=your_key_here
```

Then run the command again:

```bash
uv run python main.py "https://example.com"
```

### Module import error

Make sure the import in `main.py` matches the filename and function name in the extractor module.

For a file named `content_extractor.py` containing `extract_content`, use:

```python
from content_extractor import extract_content
```

Then call:

```python
result = extract_content(url)
```

### Chrome or ChromeDriver error

Install Chrome or Chromium and verify it can start:

```bash
google-chrome --version
```

or:

```bash
chromium --version
```

Selenium Manager commonly handles ChromeDriver automatically with modern Selenium versions, but this can fail because of browser version mismatches, restricted network access, or missing system dependencies.

### No readable text found

Some websites block automated browsers, require authentication, use consent overlays, or load content after a delay.

Try:

- Running with `headless=False`
- Increasing `wait_timeout`
- Increasing `extra_wait`
- Passing a page-specific `wait_selector`
- Checking whether the page is accessible without login

### API or model error

Verify:

- Your `OPENROUTER_API_KEY` is valid
- The selected model exists and is available to your account
- You have network access to `https://openrouter.ai/api/v1`
- The selected model is not rate-limited or unavailable

