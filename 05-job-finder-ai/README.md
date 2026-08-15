# Academic Opportunity Finder

A Python + Gradio application that collects public academic opportunities from selected websites, filters them by skills and field, uses an LLM to semantically rerank suitable candidates, and returns direct links to the original listings.

It is designed for finding:

- Academic and research jobs
- PhD projects and funded PhD positions
- Postdoctoral positions and fellowships
- Erasmus Mundus master's programmes and scholarships

> **Important:** The app links to source websites. Always verify deadlines, eligibility, funding, and application requirements on the original listing page.

## Features

- Gradio web interface
- Skill, target-field, and extra-keyword inputs
- Source selection
- Playwright browser-based extraction for JavaScript-rendered pages
- Direct source URLs in the results table
- Local keyword filtering and ranking
- Optional LLM semantic relevance reranking through OpenRouter
- LLM “Why relevant” explanations
- CSV download for the final results
- Graceful fallback to keyword ranking if the LLM call fails

## Supported sources

| Source | Opportunity type | Base URL |
|---|---|---|
| AcademicPositions | Academic jobs, research jobs, PhDs, postdocs | https://academicpositions.com/find-jobs?page=1 |
| FindAPhD | PhD projects and studentships | https://www.findaphd.com/ |
| Erasmus Mundus | Master's programmes and scholarships | https://www.eacea.ec.europa.eu/scholarships/erasmus-mundus-catalogue_en |
| Nature Careers | Scientific and research careers | https://www.nature.com/naturecareers/jobs/ |

## Project structure

```text
academic-opportunity-finder/
├── app.py                 # Gradio interface and application workflow
├── scraper.py             # Playwright collectors and site-specific selectors
├── ranker.py              # Fast local keyword ranking
├── llm_ranker.py          # Optional OpenRouter LLM semantic reranking
├── .env                   # Local secrets; never commit this file
├── .gitignore
├── pyproject.toml         # Created by uv
├── uv.lock                # Created by uv
├── README.md
└── data/                  # Automatically created CSV exports
```

## Requirements

- Linux, macOS, or Windows
- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- Chromium dependencies required by Playwright
- An OpenRouter API key if you want LLM reranking

## Installation with uv

### 1. Install uv

On Linux or macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the terminal, or load the shell configuration file:

```bash
source ~/.bashrc
```

Verify the installation:

```bash
uv --version
```

### 2. Create and enter the project directory

```bash
mkdir academic-opportunity-finder
cd academic-opportunity-finder
```

Copy the project files into this directory:

```text
app.py
scraper.py
ranker.py
llm_ranker.py
README.md
```

### 3. Initialize the uv project

```bash
uv init
```

This creates `pyproject.toml` and initializes the project metadata.

### 4. Add Python dependencies

```bash
uv add gradio pandas playwright openai python-dotenv
```

### 5. Install the Playwright browser

```bash
uv run playwright install chromium
```

On Debian/Ubuntu, if Playwright reports missing operating-system libraries, run:

```bash
uv run playwright install-deps chromium
```

Then retry:

```bash
uv run playwright install chromium
```

## OpenRouter configuration

LLM reranking is optional. The application can still use `ranker.py` when no LLM key is available, if `llm_ranker.py` is implemented to be optional.

Create `.env` in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Use this `.gitignore` file:

```gitignore
.env
.venv/
__pycache__/
data/*.csv
debug_*.png
debug_*.html
```

Do not put secrets in `app.py`, commit `.env`, or share your API key.

## Run the app

Start the Gradio application:

```bash
uv run python app.py
```

The terminal prints a local address similar to:

```text
http://127.0.0.1:7860
```

Open that address in a browser.

## Example search

Use these inputs as an initial AI/ML-oriented search:

```text
Skills
Python, PyTorch, LLM, RAG, NLP

Target field
Artificial intelligence, machine learning research

Extra keywords
robotics, automation, control systems, healthcare
```

Start by choosing **one source** such as AcademicPositions or FindAPhD. When the extraction works, enable the other sources.

## Application pipeline

```text
Selected websites
       ↓
Playwright extraction in scraper.py
       ↓
Structured records: title, organization, location, description, URL
       ↓
Local keyword ranking in ranker.py
       ↓
Top candidates only
       ↓
LLM semantic reranking in llm_ranker.py
       ↓
Gradio table, direct source links, CSV export
```

### Why use both rankers?

`ranker.py` is the fast, local first stage:

- No API usage or cost
- Filters obvious mismatches
- Provides a fallback if OpenRouter fails
- Limits how many listings are sent to the LLM

`llm_ranker.py` is the semantic second stage:

- Identifies conceptually related roles
- Can connect `control systems` with `automation`, `robotics`, or `cyber-physical systems`
- Can connect `LLM` with `foundation models`, `generative AI`, or `NLP`
- Produces a short explanation of relevance

## Test a scraper directly

Before debugging Gradio, test a source independently.

### AcademicPositions

```bash
uv run python -c "
from scraper import collect_source

items = collect_source(
    'AcademicPositions',
    max_items=5,
    headless=False,
)

for item in items:
    print(item.title, '->', item.url)
"
```

### FindAPhD

```bash
uv run python -c "
from scraper import collect_source

items = collect_source(
    'FindAPhD',
    max_items=5,
    headless=False,
)

for item in items:
    print(item.title, '->', item.url)
"
```

Use `headless=False` only for debugging. A visible Chromium window will open, allowing you to inspect consent dialogs, errors, or altered layouts.

For normal Gradio usage, use:

```python
headless=True
```

## Test extraction in the app environment

This verifies that the same uv environment used by Gradio can import and run the collector:

```bash
uv run python -c "
from scraper import collect_sources

records = collect_sources(
    selected_sources=['AcademicPositions'],
    max_items=10,
    headless=True,
)

print('Total:', len(records))

for record in records:
    print(record['title'])
"
```

## LLM output contract

The LLM should receive cleaned candidate records, not full raw HTML. It must return a JSON object with this shape:

```json
{
  "results": [
    {
      "url": "https://original-source.example/listing",
      "relevance_score": 84,
      "reason": "Matches Python and machine-learning research interests.",
      "matched_skills": ["Python", "Machine Learning"]
    }
  ]
}
```

The program must preserve URLs extracted by `scraper.py`. Do not accept a new or modified URL generated by the LLM.

## Troubleshooting

### `No listings were extracted`

1. Select one source only.
2. Test that source using `headless=False`.
3. Check terminal logs for HTTP status, final URL, card count, and errors.
4. Check for an access-denied page, consent banner, or a changed page layout.
5. Update only the selectors for the affected source.
6. Restart Gradio after changing Python files:

```bash
uv run python app.py
```

### A source works in a terminal test but not Gradio

Ensure you launch both commands from the same project directory and use `uv run` for both:

```bash
uv run python app.py
```

Also check that `app.py` imports the intended local files:

```python
from scraper import SOURCES, collect_sources
from ranker import rank_listings
from llm_ranker import llm_rerank
```

### LLM error: `'str' object has no attribute 'get'`

The model returned an unexpected JSON shape, often a JSON-encoded string instead of an array of objects. In `llm_ranker.py`:

- Parse JSON with `json.loads()`.
- Verify that `results` is a Python list.
- Skip non-dictionary entries before calling `.get()`.
- Print the raw LLM response during debugging.

### Browser binary or dependency error

Reinstall Chromium:

```bash
uv run playwright install chromium
```

For Debian/Ubuntu dependencies:

```bash
uv run playwright install-deps chromium
```

### `OPENROUTER_API_KEY` missing

Confirm `.env` is in the same directory from which you run `uv run python app.py`:

```bash
cat .env
```

Expected shape:

```env
OPENROUTER_API_KEY=...
```

## Responsible collection

- Review each website's terms of service, robots policy, and permitted access methods before deployment.
- Use a reasonable rate limit and cache results where possible.
- Do not bypass login requirements, paywalls, CAPTCHAs, or anti-bot measures.
- Prefer official APIs, RSS feeds, exports, or approved integrations when a source provides them.
- Keep the tool for personal research or other authorized use.

## Future improvements

- Cache listings with SQLite and a fetch timestamp
- Add deadline parsing and sorting
- Add country, remote-work, opportunity-type, and funding filters
- Visit each result detail page only for the top candidates to obtain richer descriptions
- Add asynchronous collection for faster multi-source searches
- Add a source-specific status panel to the Gradio interface
- Add Pydantic validation for LLM output
- Add Docker deployment for a VPS

## License

Choose a license before publishing the repository. For a private learning project, you may keep it unlicensed until you decide how others may use it.
