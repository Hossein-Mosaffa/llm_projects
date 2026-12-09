"""
league.py

League logic: the list of models, playing games, Elo bookkeeping and
saving results. The web app (app.py) uses everything in here.

You can still run a league in the terminal without the web page:
    python league.py            # one round (each pair plays twice)
    python league.py 3          # three rounds
    python league.py --reset    # wipe ratings.json and start from 1500
"""

import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

from connect_four import Board, PLAYER_PIECES
from elo import STARTING_RATING, update_ratings
from players import APIUnavailable, Forfeit, make_client, make_player


# ---------------------------------------------------------------------------
# League configuration: EDIT THIS LIST
# ---------------------------------------------------------------------------

# Model IDs exactly as written on https://openrouter.ai/models
# Free models end in ":free". "random" is the built-in random baseline.
MODELS = [
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "random",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "~recursive/flint-latest:free",
    # Add more models here, for example copy another ":free" model ID
    # from the OpenRouter website.
]

# The name your own games are recorded under in the leaderboard.
HUMAN_NAME = "human (you)"

RATINGS_FILE = Path("ratings.json")
GAMES_FILE = Path("games.jsonl")


# ---------------------------------------------------------------------------
# Saving and loading ratings
# ---------------------------------------------------------------------------

def load_ratings() -> dict:
    """Read ratings.json, or start empty if it doesn't exist yet."""
    if RATINGS_FILE.exists():
        return json.loads(RATINGS_FILE.read_text())
    return {}


def save_ratings(ratings: dict) -> None:
    RATINGS_FILE.write_text(json.dumps(ratings, indent=2))


def ensure_player(ratings: dict, name: str) -> None:
    """Give a new player a starting record."""
    if name not in ratings:
        ratings[name] = {
            "rating": STARTING_RATING,
            "games": 0, "wins": 0, "losses": 0, "draws": 0, "forfeits": 0,
        }


def reset_league() -> None:
    """Delete all saved ratings and games."""
    RATINGS_FILE.unlink(missing_ok=True)
    GAMES_FILE.unlink(missing_ok=True)


def log_game(record: dict) -> None:
    """Append one game to games.jsonl."""
    with GAMES_FILE.open("a") as file:
        file.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Playing one game, one move at a time
# ---------------------------------------------------------------------------

def play_game_steps(player_x, player_o):
    """
    Play one full game, YIELDING after every move so a caller (the web
    page or the terminal) can show the board as the game goes on.

    Yields dicts like:
        {"type": "move", "piece": "X", "player": "...", "column": 4, "board": Board}
    and finally:
        {"type": "end", "winner": "X" | "O" | None, "reason": "...", "board": Board}
    winner None means a draw.

    Raises APIUnavailable if the API failed and the game should not count.
    """
    board = Board()
    players = {"X": player_x, "O": player_o}
    turn = 0

    while True:
        piece = PLAYER_PIECES[turn % 2]
        player = players[piece]

        try:
            column = player.choose_move(board, piece)
        except Forfeit as reason:
            other = "O" if piece == "X" else "X"
            yield {"type": "end", "winner": other, "reason": f"forfeit: {reason}", "board": board}
            return

        board.drop(column, piece)
        yield {"type": "move", "piece": piece, "player": player.name,
               "column": column, "board": board}

        if board.winner():
            yield {"type": "end", "winner": piece, "reason": "four in a row", "board": board}
            return
        if board.is_full():
            yield {"type": "end", "winner": None, "reason": "board full", "board": board}
            return

        turn += 1


# ---------------------------------------------------------------------------
# Recording a result
# ---------------------------------------------------------------------------

def record_result(name_x: str, name_o: str, winner: str | None,
                  reason: str, moves: list[int]) -> float:
    """
    Update Elo and win/loss counts for both players, save to disk,
    and log the game. Returns how much X's rating changed.
    """
    ratings = load_ratings()
    ensure_player(ratings, name_x)
    ensure_player(ratings, name_o)

    if winner == "X":
        score_x = 1.0
    elif winner == "O":
        score_x = 0.0
    else:
        score_x = 0.5

    old_x = ratings[name_x]["rating"]
    old_o = ratings[name_o]["rating"]
    new_x, new_o = update_ratings(old_x, old_o, score_x)
    ratings[name_x]["rating"] = new_x
    ratings[name_o]["rating"] = new_o

    for name, score in [(name_x, score_x), (name_o, 1 - score_x)]:
        stats = ratings[name]
        stats["games"] += 1
        if score == 1.0:
            stats["wins"] += 1
        elif score == 0.0:
            stats["losses"] += 1
            if reason.startswith("forfeit"):
                stats["forfeits"] += 1
        else:
            stats["draws"] += 1

    save_ratings(ratings)
    log_game({
        "time": datetime.now().isoformat(timespec="seconds"),
        "x": name_x, "o": name_o,
        "winner": winner, "reason": reason,
        "moves": moves,
        "rating_change_x": round(new_x - old_x, 1),
    })
    return new_x - old_x


def leaderboard_rows() -> list[list]:
    """The leaderboard as a list of rows, best rating first."""
    ratings = load_ratings()
    ranked = sorted(ratings.items(), key=lambda item: item[1]["rating"], reverse=True)
    return [
        [position, name, round(stats["rating"]), stats["games"], stats["wins"],
         stats["losses"], stats["draws"], stats["forfeits"]]
        for position, (name, stats) in enumerate(ranked, start=1)
    ]


LEADERBOARD_HEADERS = ["#", "Model", "Elo", "Games", "W", "L", "D", "Forfeits"]


def all_fixtures(models: list[str], rounds: int = 1) -> list[tuple[str, str]]:
    """Every pair in both orders, so each model goes first once per round."""
    return list(itertools.permutations(models, 2)) * rounds


# ---------------------------------------------------------------------------
# Terminal version (optional)
# ---------------------------------------------------------------------------

def main() -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    args = sys.argv[1:]

    if "--reset" in args:
        reset_league()
        console.print("[yellow]Ratings and game log wiped.[/yellow]")
        return

    rounds = int(args[0]) if args else 1
    if len(MODELS) < 2:
        raise SystemExit("Add at least two entries to MODELS in league.py.")

    client = make_client()
    players = {name: make_player(name, client) for name in MODELS}
    fixtures = all_fixtures(MODELS, rounds)

    for number, (name_x, name_o) in enumerate(fixtures, start=1):
        console.rule(f"Game {number}/{len(fixtures)}: {name_x} (X) vs {name_o} (O)")
        try:
            for step in play_game_steps(players[name_x], players[name_o]):
                if step["type"] == "move":
                    console.print(f"  {step['piece']} [cyan]{step['player']}[/cyan] "
                                  f"plays column {step['column']}")
                else:
                    end = step
        except APIUnavailable as error:
            console.print(f"[red]Game cancelled, API problem:[/red] {error}")
            continue

        console.print(end["board"].to_text())
        record_result(name_x, name_o, end["winner"], end["reason"], end["board"].moves)
        if end["winner"]:
            winner_name = name_x if end["winner"] == "X" else name_o
            console.print(f"[bold green]{winner_name} wins[/bold green] ({end['reason']})")
        else:
            console.print("[bold]Draw[/bold] (board full)")

    table = Table(title="Connect Four LLM League", header_style="bold magenta")
    for header in LEADERBOARD_HEADERS:
        table.add_column(header)
    for row in leaderboard_rows():
        table.add_row(*[str(value) for value in row])
    console.print(table)


if __name__ == "__main__":
    main()
