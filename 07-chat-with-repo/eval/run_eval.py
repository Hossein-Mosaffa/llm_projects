"""Measure retrieval quality on a hand-written set of questions.

For each question we know which file (and optionally which function) holds the answer.
We search with each mode and record the rank of the first correct chunk.

    uv run eval/run_eval.py                       # uses eval/questions.json
    uv run eval/run_eval.py --modes keyword       # no embeddings needed

Metrics (over the top 10 results):
- MRR (mean reciprocal rank): 1 if the right chunk is first, 1/2 if second, ... 0 if missing
- Hit@5: share of questions with a correct chunk in the top 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

import chromadb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embeddings import make_embedder  # noqa: E402
from index import build_index  # noqa: E402
from sources import load_repo  # noqa: E402

TOP = 10


def first_correct_rank(hits, path: str, symbol: str | None) -> int | None:
    for rank, h in enumerate(hits, 1):
        if h.chunk.path == path and (not symbol or h.chunk.symbol.split(".")[-1] == symbol
                                     or symbol in h.chunk.text):
            return rank
    return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default=str(Path(__file__).parent / "questions.json"))
    p.add_argument("--repo", help="override the repo in the questions file")
    p.add_argument("--modes", nargs="+", default=["keyword", "vector", "hybrid"])
    p.add_argument("--verbose", action="store_true", help="print the rank for every question")
    args = p.parse_args()

    spec = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    repo = load_repo(args.repo or spec["repo"])
    # The evaluated repo may contain the question file itself. It would match every
    # question word for word and push the real answers down, so leave it out.
    own = Path(args.questions).resolve().parts[-2:]
    repo.files = [f for f in repo.files if PurePosixPath(f.path).parts[-2:] != own]

    if args.modes == ["keyword"]:
        class NoEmbedder:     # keyword mode never calls embed(); vectors are just placeholders
            name = "none"
            def embed(self, texts):
                return [[1.0, 0.0] for _ in texts]
        embedder = NoEmbedder()
    else:
        embedder = make_embedder()
    # In memory, so the scores always reflect the current files and the filtered index
    # never replaces the one saved for chatting.
    messages: list[str] = []
    index = build_index(repo, embedder, log=messages.append, client=chromadb.EphemeralClient())
    skipped = [m for m in messages if m.startswith("skipped ")]
    if skipped:     # scores on a partial index would be meaningless
        print(f"Error: {len(skipped)} of {len(repo.files)} files could not be read.\n"
              f"First one: {skipped[0]}\n"
              "To avoid GitHub's rate limit, pass a local copy with --repo.", file=sys.stderr)
        return 1

    print(f"{len(spec['questions'])} questions on {repo.name} ({len(index)} chunks)\n")
    print(f"{'mode':10} {'MRR':>6} {'Hit@5':>6}")
    for mode in args.modes:
        rr, hit5 = [], 0
        for item in spec["questions"]:
            hits = index.search(item["q"], embedder, k=TOP, mode=mode)
            rank = first_correct_rank(hits, item["path"], item.get("symbol"))
            rr.append(1 / rank if rank else 0.0)
            hit5 += bool(rank and rank <= 5)
            if args.verbose:
                print(f"  [{mode}] rank {rank or '-':>2}  {item['q']}")
        print(f"{mode:10} {sum(rr) / len(rr):6.2f} {hit5 / len(rr):6.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
