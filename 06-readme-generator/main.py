"""Command-line interface.

Examples:
    uv run main.py https://github.com/owner/repo
    uv run main.py owner/repo --max-files 8 -o docs/README.draft.md
    uv run main.py ../my-local-project --model openai/gpt-4o-mini
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

import llm
from sources import load_repo

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a README.md for a GitHub repo or local folder.")
    p.add_argument("source", help="GitHub URL, owner/repo, or path to a local folder")
    p.add_argument("-o", "--output", default="README.generated.md",
                   help="where to save the result (default: README.generated.md)")
    p.add_argument("--model", default=llm.DEFAULT_MODEL, help="OpenRouter model id")
    p.add_argument("--max-files", type=int, default=12,
                   help="how many files to send to the model (default: 12)")
    p.add_argument("--no-llm-select", action="store_true",
                   help="pick files with the built-in heuristic instead of an LLM call")
    p.add_argument("--force", action="store_true", help="allow overwriting an existing README.md")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.output)
    if out.name.lower() == "readme.md" and out.exists() and not args.force:
        console.print(f"[red]{out} already exists. Use --force to overwrite it.[/red]")
        return 1

    try:
        client = llm.make_client()
        with console.status("Loading repository..."):
            repo = load_repo(args.source)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        return 1

    if not repo.files:
        console.print("[red]No readable files found.[/red]")
        return 1
    console.print(f"[bold]{repo.name}[/bold]: {len(repo.files)} files after filtering")
    if repo.truncated:
        console.print("[yellow]GitHub truncated the file tree; very large repos may be incomplete.[/yellow]")

    # Step 1: choose files
    if args.no_llm_select:
        paths, used_llm = llm.heuristic_select(repo.files, args.max_files), False
    else:
        with console.status(f"Choosing files with {args.model}..."):
            paths, used_llm = llm.select_files(
                client, args.model, repo.name, repo.description, repo.files, args.max_files)

    with console.status("Reading files..."):
        contents, skipped = llm.build_contents(repo.read, paths)

    table = Table(title=f"Files sent to the model ({'chosen by LLM' if used_llm else 'heuristic'})")
    table.add_column("Path")
    table.add_column("Status")
    for path in paths:
        table.add_row(path, "[yellow]skipped[/yellow]" if path in skipped else "[green]sent[/green]")
    console.print(table)

    # Step 2: write the README, rendering it live as it streams in
    text = ""
    try:
        with Live(Markdown(""), console=console, refresh_per_second=8,
                  vertical_overflow="visible") as live:
            for chunk in llm.write_readme(client, args.model, repo.name, repo.description,
                                          repo.files, contents):
                text += chunk
                live.update(Markdown(text))
    except Exception as e:
        console.print(f"[red]Model call failed:[/red] {e}")
        return 1

    if not text.strip():
        console.print("[red]The model returned an empty response. Try another --model.[/red]")
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(llm.clean_markdown(text), encoding="utf-8")
    console.print(Panel(f"Saved to [bold]{out}[/bold]. Review it before committing: "
                        "the model only saw the files listed above.", style="green"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
