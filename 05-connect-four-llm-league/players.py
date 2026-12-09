"""
players.py

The "players" in the league. Each player is something that looks at a
board and picks a column.

Two kinds of player:
  - LLMPlayer:    asks a model on OpenRouter for its move.
  - RandomPlayer: picks a random legal column. Free, instant, and a great
                  baseline. A model that can't beat random is not reasoning.

To add a player to the league, put its name in MODELS inside league.py.
The special name "random" creates a RandomPlayer.
"""

import json
import os
import random
import re
import time

from dotenv import load_dotenv
from openai import OpenAI

from connect_four import Board


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# How many times a model may give an invalid answer in one turn before it
# forfeits the game. Illegal moves are part of the test, so we don't let
# a model fail forever.
MAX_BAD_ANSWERS = 3

# How many times we retry when the API itself fails (rate limit, timeout).
# These are NOT the model's fault, so they never count as bad answers.
MAX_API_RETRIES = 3
API_RETRY_WAIT_SECONDS = 10


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class Forfeit(Exception):
    """The player kept giving illegal or unreadable moves. It loses."""


class APIUnavailable(Exception):
    """OpenRouter kept failing. The game should be cancelled, not rated."""


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """
You are an expert Connect Four player.

Rules:
- The board has 6 rows and 7 columns, numbered 1 to 7.
- Players take turns dropping a piece into a column. The piece falls to the
  lowest empty cell in that column.
- The first player to get 4 of their pieces in a row (horizontally,
  vertically or diagonally) wins.
- "." is an empty cell. The top line of the board shows column numbers.
  The bottom line of the board is the floor.

Think about: winning immediately if you can, blocking your opponent's
immediate win, and building threats.

Reply with JSON only, in exactly this format:
{"column": <number from 1 to 7>}
"""

USER_PROMPT_TEMPLATE = """
You are playing as "{piece}". Your opponent is "{opponent}".

Current board:
{board}

Legal columns you can play: {legal}

Which column do you play? Reply with JSON only: {{"column": <number>}}
"""


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------

class RandomPlayer:
    """Picks any legal column at random. Our baseline."""

    def __init__(self) -> None:
        self.name = "random"

    def choose_move(self, board: Board, piece: str) -> int:
        return random.choice(board.legal_columns())


class LLMPlayer:
    """Asks a model on OpenRouter which column to play."""

    def __init__(self, model: str, client: OpenAI) -> None:
        self.name = model
        self.client = client

    def choose_move(self, board: Board, piece: str) -> int:
        opponent = "O" if piece == "X" else "X"
        legal = board.legal_columns()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_PROMPT_TEMPLATE.format(
                    piece=piece,
                    opponent=opponent,
                    board=board.to_text(),
                    legal=legal,
                ),
            },
        ]

        for attempt in range(1, MAX_BAD_ANSWERS + 1):
            reply = self._ask(messages)
            column = parse_column(reply)

            if column in legal:
                return column

            # Tell the model what went wrong and let it try again.
            messages.append({"role": "assistant", "content": reply})
            messages.append({
                "role": "user",
                "content": (
                    f"That is not a legal move. You must choose one of {legal}. "
                    'Reply with JSON only: {"column": <number>}'
                ),
            })

        raise Forfeit(f"{self.name} gave {MAX_BAD_ANSWERS} invalid answers in a row.")

    def _ask(self, messages: list[dict[str, str]]) -> str:
        """Call the API, retrying when OpenRouter itself has a problem."""
        last_error = None
        for attempt in range(1, MAX_API_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.name,
                    messages=messages,
                )
                return response.choices[0].message.content or ""
            except Exception as error:   # rate limits, timeouts, etc.
                last_error = error
                if attempt < MAX_API_RETRIES:
                    time.sleep(API_RETRY_WAIT_SECONDS)
        raise APIUnavailable(f"{self.name}: {last_error}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_column(reply: str) -> int | None:
    """
    Pull the column number out of the model's reply.

    We try, in order:
      1. Real JSON like {"column": 4}
      2. "column": 4 written somewhere inside a longer reply
    If both fail we return None, which counts as a bad answer.
    """
    text = reply.strip()

    # Some models wrap JSON in ```json ... ``` fences. Remove them.
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        data = json.loads(text)
        return int(data["column"])
    except (ValueError, KeyError, TypeError):
        pass

    # Use the LAST match, because reasoning models often "think out loud"
    # about several columns before giving the final answer.
    matches = re.findall(r'"?column"?\s*:\s*(\d+)', text)
    if matches:
        return int(matches[-1])

    return None


def make_client() -> OpenAI | None:
    """Create the OpenRouter client, or return None if there is no API key."""
    load_dotenv(override=True)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def make_player(name: str, client: OpenAI | None):
    """Turn a name from the MODELS list into a player object."""
    if name == "random":
        return RandomPlayer()
    if client is None:
        raise SystemExit(
            f"Model '{name}' needs OPENROUTER_API_KEY in your .env file."
        )
    return LLMPlayer(name, client)
