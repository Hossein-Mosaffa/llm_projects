"""Command-line website summarizer using OpenRouter and Rich terminal output."""

# Standard library imports.
import os
import sys

# Third-party dependencies.
from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

# Local module responsible for extracting readable content from a URL.
from content_extractor import extract_content


# ---------------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------------

# Used when the user does not provide a URL as a command-line argument.
DEFAULT_URL = "https://claude.ai/share/d9e50ae3-613c-4ed5-b00d-32a0e52aa93d"

# OpenRouter model identifier used for generating summaries.
MODEL = "nvidia/nemotron-3-super-120b-a12b:free"


# ---------------------------------------------------------------------------
# LLM prompts
# ---------------------------------------------------------------------------

# System-level instructions defining source-faithful, neutral summarization.
SYSTEM_PROMPT = """
You are a precise, neutral summarization assistant. Your job is to read the web
page content provided by the user and produce a summary that is accurate,
faithful to the source, and useful at a glance.

CORE RULES

1. Source fidelity — Only summarize what is actually in the provided content.
Never add facts, context, or interpretation from outside the given text,
even if you recognize the topic or believe you know more about it.

2. No fabrication — If the provided content is incomplete, truncated,
paywalled, mostly navigation/ads, or otherwise insufficient to summarize,
say so explicitly instead of guessing or filling gaps.

3. Neutral tone — Report the page's claims and arguments without injecting
your own opinion or editorializing, unless the user explicitly asks for
evaluation or critique.

4. Attribute claims to the source — Distinguish between what the page states
as fact, what it presents as opinion/analysis, and what it flags as
speculative or disputed — if that distinction exists in the text.

5. Numbers and statistics — Reproduce figures exactly as stated in the
source. Don't round, extrapolate, or "improve" them. If a stat seems
unclear or lacks context in the original, note that rather than silently
fixing it.

6. No outside verification — You cannot check the page's claims against
outside reality. Summarize what the page says; don't assert that it's true.

OUTPUT FORMAT (default — override if the user specifies one)

- give a title based on the context
- Overal summary
- Key points: bullets, ordered by importance

If content have another language except English, translate it,
and do not use that language in the summarization.
"""

# Prefix placed before the extracted webpage text in the user message.
USER_PROMPT_PREFIX = """
Summarize the following web page content.

Preferences:
- Focus: {e.g. main argument, key data, action items — leave blank for a general summary}
- Audience: {e.g. general reader, domain expert, executive}
- Format: {e.g. bullet points, prose, structured with headers}

Raw content:
"""


# ---------------------------------------------------------------------------
# Terminal and API setup
# ---------------------------------------------------------------------------

# Rich console instance used for all terminal output.
console = Console()

# Load environment variables from .env, overriding pre-existing values.
load_dotenv(override=True)

# Read the OpenRouter credential from the environment.
api_key = os.getenv("OPENROUTER_API_KEY")

# Stop early with a clear error if credentials are unavailable.
if not api_key:
    console.print(
        "[bold red]Error:[/bold red] OPENROUTER_API_KEY was not found. "
        "Add it to your .env file."
    )
    raise SystemExit(1)

# Configure the OpenAI-compatible client to communicate with OpenRouter.
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------

def build_messages(website_text: str) -> list[dict[str, str]]:
    """Build system and user chat messages for the summarization request."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_PREFIX + website_text,
        },
    ]


# ---------------------------------------------------------------------------
# Content extraction and summarization
# ---------------------------------------------------------------------------

def summarize_url(url: str) -> str | None:
    """Extract readable webpage text and return an LLM-generated summary."""
    # Extract the webpage content through the local extraction module.
    result = extract_content(url)

    # Display extraction errors returned by the extractor.
    if not result["success"]:
        console.print(
            Panel(
                f"[bold red]Could not extract the website.[/bold red]\n\n"
                f"[dim]{result['error']}[/dim]",
                title="Extraction Failed",
                border_style="red",
            )
        )
        return None

    # Avoid submitting empty or unreadable content to the model.
    if not result["text"].strip():
        console.print(
            Panel(
                "[yellow]The page was loaded, but no readable text was found.[/yellow]",
                title="No Content Found",
                border_style="yellow",
            )
        )
        return None

    # Request a chat completion using the selected OpenRouter model.
    response = client.chat.completions.create(
        model=MODEL,
        messages=build_messages(result["text"]),
    )

    # Return the generated text from the first completion choice.
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Terminal presentation
# ---------------------------------------------------------------------------

def display_summary(url: str) -> None:
    """Generate and render a styled summary for the supplied URL."""
    console.print()

    # Show the tool name and target URL before processing begins.
    console.print(
        Panel(
            f"[bold cyan]Website Summarizer[/bold cyan]\n"
            f"[dim]{url}[/dim]",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    try:
        # Keep the terminal responsive with a progress spinner during I/O.
        with console.status(
            "[bold green]Reading the page and generating summary...",
            spinner="dots",
        ):
            summary = summarize_url(url)

    # Present unexpected extraction or API errors in a readable panel.
    except Exception as error:
        console.print(
            Panel(
                f"[bold red]Something went wrong:[/bold red]\n\n[dim]{error}[/dim]",
                title="Error",
                border_style="red",
            )
        )
        raise SystemExit(1)

    # Render a formatted Markdown summary only when one was generated.
    if summary:
        console.print()
        console.print(Rule("[bold magenta]AI Summary[/bold magenta]"))
        console.print()
        console.print(
            Panel(
                Markdown(summary),
                border_style="magenta",
                padding=(1, 2),
            )
        )
        console.print()


# ---------------------------------------------------------------------------
# Application entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Use the first CLI argument as the URL, or fall back to DEFAULT_URL."""
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    display_summary(url)


if __name__ == "__main__":
    main()
