"""Terminal chat with a repository.

    uv run main.py https://github.com/owner/repo
    uv run main.py ../some/local/project --rebuild
    uv run main.py owner/repo -q "How are secrets filtered?"
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown

from chat import answer, format_sources, make_client
from embeddings import make_embedder
from index import build_index
from sources import load_repo

console = Console()


def main() -> int:
    p = argparse.ArgumentParser(description="Ask questions about a GitHub repo or local folder.")
    p.add_argument("source", help="GitHub URL, owner/repo, or local folder")
    p.add_argument("--rebuild", action="store_true", help="re-index even if a saved index exists")
    p.add_argument("-k", type=int, default=8, help="chunks retrieved per question (default 8)")
    p.add_argument("-q", "--question", help="ask one question and exit")
    args = p.parse_args()

    try:
        client, embedder = make_client(), make_embedder()
        with console.status("Loading repository..."):
            repo = load_repo(args.source)
        with console.status("Indexing...") as status:
            index = build_index(repo, embedder, args.rebuild, log=lambda m: status.update(m))
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        return 1
    console.print(f"[bold]{repo.name}[/bold]: {len(index)} chunks indexed. "
                  "Type a question, or 'exit' to quit.\n")

    history: list[dict] = []
    while True:
        question = args.question or console.input("[bold cyan]> [/bold cyan]").strip()
        if question.lower() in {"exit", "quit", ""}:
            return 0
        try:
            hits, query, stream = answer(client, index, embedder, question, history, args.k)
            if query != question:
                console.print(f"[dim]searching for: {query}[/dim]")
            text = ""
            with Live(Markdown(""), console=console, refresh_per_second=8) as live:
                for piece in stream:
                    text += piece
                    live.update(Markdown(text))
            console.print(Markdown("**Sources**\n" + format_sources(hits, index, text)))
            console.print()
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            text = ""
        if args.question:
            return 0 if text else 1
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": text}]


if __name__ == "__main__":
    sys.exit(main())
