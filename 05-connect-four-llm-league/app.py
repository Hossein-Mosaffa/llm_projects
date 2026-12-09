"""
app.py

The Gradio web app for the Connect Four LLM League.

Run it with:
    python app.py
then open the address it prints (usually http://127.0.0.1:7860).

Three tabs:
  1. Watch a match:  pick two models and watch them play move by move.
  2. Play vs a model: click a column to drop your piece.
  3. Leaderboard:    Elo table, plus a button to run a full league round.
"""

import time

import gradio as gr

from connect_four import COLS, ROWS, Board, EMPTY
from league import (
    HUMAN_NAME, LEADERBOARD_HEADERS, MODELS,
    all_fixtures, leaderboard_rows, play_game_steps, record_result, reset_league,
)
from players import APIUnavailable, Forfeit, make_client, make_player


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

# Short pause after each move so you can actually watch the game.
MOVE_DELAY_SECONDS = 0.5

client = make_client()

# Without an API key only the random player can play.
if client is None:
    AVAILABLE = ["random"]
    KEY_WARNING = ("⚠️ No OPENROUTER_API_KEY found in your .env file, "
                   "so only the 'random' player is available.")
else:
    AVAILABLE = MODELS
    KEY_WARNING = ""

# Create each player once and reuse it.
PLAYERS = {name: make_player(name, client) for name in AVAILABLE}


# ---------------------------------------------------------------------------
# Drawing the board
# ---------------------------------------------------------------------------

PIECE_COLOURS = {"X": "#e63946", "O": "#ffd60a", EMPTY: "#f1f1f1"}


def board_html(board: Board | None) -> str:
    """Draw the board as an HTML table of coloured circles."""
    if board is None:
        board = Board()

    last_row, last_col = board.last_position()
    cell = ("width:40px;height:40px;border-radius:50%;margin:3px;"
            "box-sizing:border-box;")
    # Gradio adds borders and padding to tables; switch them off.
    td = "style='padding:0;border:none;background:none'"

    rows_html = ""
    # Column numbers above the board.
    rows_html += "<tr>" + "".join(
        f"<td style='padding:2px;border:none;text-align:center;font-weight:bold;color:#fff'>{c}</td>"
        for c in range(1, COLS + 1)
    ) + "</tr>"

    for r in range(ROWS):
        rows_html += "<tr>"
        for c in range(COLS):
            colour = PIECE_COLOURS[board.grid[r][c]]
            # A white ring marks the most recent move.
            ring = "border:4px solid #fff;" if (r, c) == (last_row, last_col) else ""
            rows_html += f"<td {td}><div style='{cell}background:{colour};{ring}'></div></td>"
        rows_html += "</tr>"

    legend = ("<div style='margin-top:8px'>"
              f"<span style='color:{PIECE_COLOURS['X']}'>●</span> X (goes first) &nbsp; "
              f"<span style='color:{PIECE_COLOURS['O']}'>●</span> O</div>")

    return ("<div style='display:inline-block;background:#1d4ed8;padding:10px;"
            f"border-radius:12px'><table style='border-collapse:collapse;border:none;margin:0'>{rows_html}"
            f"</table></div>{legend}")


def describe_end(end: dict, name_x: str, name_o: str) -> str:
    if end["winner"] is None:
        return "🤝 Draw, the board is full."
    winner_name = name_x if end["winner"] == "X" else name_o
    return f"🏆 {winner_name} ({end['winner']}) wins: {end['reason']}"


# ---------------------------------------------------------------------------
# Tab 1: Watch a match
# ---------------------------------------------------------------------------

def watch_match(name_x: str, name_o: str):
    """Play one game between two players, updating the page after every move."""
    if name_x == name_o:
        yield board_html(None), "Pick two different players.", gr.skip()
        return

    log = [f"{name_x} (X) vs {name_o} (O)", ""]
    yield board_html(None), "\n".join(log + [f"{name_x} is thinking..."]), gr.skip()

    try:
        for step in play_game_steps(PLAYERS[name_x], PLAYERS[name_o]):
            if step["type"] == "move":
                log.append(f"{step['piece']}  {step['player']} plays column {step['column']}")
                next_name = name_o if step["piece"] == "X" else name_x
                yield (board_html(step["board"]),
                       "\n".join(log + [f"{next_name} is thinking..."]), gr.skip())
                time.sleep(MOVE_DELAY_SECONDS)
            else:
                end = step
    except APIUnavailable as error:
        log.append(f"\n❌ Game cancelled (not rated). API problem: {error}")
        yield gr.skip(), "\n".join(log), gr.skip()
        return

    change = record_result(name_x, name_o, end["winner"], end["reason"], end["board"].moves)
    log += ["", describe_end(end, name_x, name_o),
            f"Elo change for {name_x}: {change:+.1f}, for {name_o}: {-change:+.1f}"]
    yield board_html(end["board"]), "\n".join(log), leaderboard_rows()


# ---------------------------------------------------------------------------
# Tab 2: Play against a model
# ---------------------------------------------------------------------------

def new_human_game() -> dict:
    """The 'memory' for one human game, kept in gr.State between clicks."""
    return {"board": None, "human": "X", "model": None, "over": True}


def finish_human_game(game: dict, winner: str | None, reason: str) -> str:
    """Record the result and return a message for the player."""
    game["over"] = True
    board = game["board"]
    if game["human"] == "X":
        name_x, name_o = HUMAN_NAME, game["model"]
    else:
        name_x, name_o = game["model"], HUMAN_NAME
    record_result(name_x, name_o, winner, reason, board.moves)

    if winner is None:
        return "🤝 Draw, the board is full."
    if winner == game["human"]:
        return f"🎉 You win! ({reason})"
    return f"😞 {game['model']} wins ({reason})."


def model_turn(game: dict) -> str | None:
    """
    Let the model make one move. Returns a message if the game ended,
    otherwise None.
    """
    board = game["board"]
    model_piece = "O" if game["human"] == "X" else "X"
    try:
        column = PLAYERS[game["model"]].choose_move(board, model_piece)
    except Forfeit as reason:
        return finish_human_game(game, game["human"], f"forfeit: {reason}")
    except APIUnavailable as error:
        game["over"] = True
        return f"❌ Game cancelled (not rated). API problem: {error}"

    board.drop(column, model_piece)
    if board.winner():
        return finish_human_game(game, model_piece, "four in a row")
    if board.is_full():
        return finish_human_game(game, None, "board full")
    return None


def start_human_game(model_name: str, who_first: str):
    game = {"board": Board(), "model": model_name, "over": False,
            "human": "X" if who_first == "Me" else "O"}
    you = f"You are {'🔴 X' if game['human'] == 'X' else '🟡 O'}."

    if game["human"] == "X":
        yield board_html(game["board"]), f"{you} Your move: click a column.", game
        return

    yield board_html(game["board"]), f"{you} {model_name} is thinking...", game
    message = model_turn(game)
    yield (board_html(game["board"]),
           message or f"{you} Your move: click a column.", game)


def human_move(column: int, game: dict):
    board = game["board"]
    if board is None or game["over"]:
        yield gr.skip(), "Press 'Start new game' first.", game
        return
    if column not in board.legal_columns():
        yield gr.skip(), f"Column {column} is full, pick another.", game
        return

    board.drop(column, game["human"])
    if board.winner():
        yield board_html(board), finish_human_game(game, game["human"], "four in a row"), game
        return
    if board.is_full():
        yield board_html(board), finish_human_game(game, None, "board full"), game
        return

    yield board_html(board), f"{game['model']} is thinking...", game
    message = model_turn(game)
    yield board_html(board), message or "Your move: click a column.", game


def make_column_handler(column: int):
    """
    Each of the 7 buttons needs its own function that 'remembers' its
    column number. This creates one such function per button.
    """
    def handler(game: dict):
        yield from human_move(column, game)
    return handler


# ---------------------------------------------------------------------------
# Tab 3: Leaderboard and full league rounds
# ---------------------------------------------------------------------------

def run_league_round():
    """Play every pair twice, updating the board, log and table as it goes."""
    if len(AVAILABLE) < 2:
        yield board_html(None), "You need at least two players. Add your API key and models.", gr.skip()
        return

    fixtures = all_fixtures(AVAILABLE)
    log = [f"League round: {len(fixtures)} games", ""]

    for number, (name_x, name_o) in enumerate(fixtures, start=1):
        log.append(f"Game {number}/{len(fixtures)}: {name_x} (X) vs {name_o} (O)")
        yield board_html(None), "\n".join(log), gr.skip()
        try:
            for step in play_game_steps(PLAYERS[name_x], PLAYERS[name_o]):
                if step["type"] == "end":
                    end = step
                yield board_html(step["board"]), "\n".join(log), gr.skip()
        except APIUnavailable as error:
            log.append(f"   ❌ cancelled, API problem: {error}")
            continue

        record_result(name_x, name_o, end["winner"], end["reason"], end["board"].moves)
        log.append("   " + describe_end(end, name_x, name_o))
        yield board_html(end["board"]), "\n".join(log), leaderboard_rows()

    log.append("\nRound finished.")
    yield gr.skip(), "\n".join(log), leaderboard_rows()


def reset_clicked(confirmed: bool):
    if not confirmed:
        return gr.skip(), "Tick the box first if you really want to delete all results."
    reset_league()
    return leaderboard_rows(), "All ratings and games deleted. Everyone starts again at 1500."


# ---------------------------------------------------------------------------
# The page layout
# ---------------------------------------------------------------------------

with gr.Blocks(title="Connect Four LLM League") as demo:
    gr.Markdown("# 🔴🟡 Connect Four LLM League\n"
                "Language models play Connect Four and earn Elo ratings.")
    if KEY_WARNING:
        gr.Markdown(KEY_WARNING)

    # ---- Tab 1 ----
    with gr.Tab("Watch a match"):
        with gr.Row():
            pick_x = gr.Dropdown(AVAILABLE, value=AVAILABLE[0], label="🔴 X (goes first)")
            pick_o = gr.Dropdown(AVAILABLE, value=AVAILABLE[-1], label="🟡 O")
        watch_button = gr.Button("▶ Play match", variant="primary")
        with gr.Row():
            watch_board = gr.HTML(board_html(None))
            watch_log = gr.Textbox(label="Moves", lines=16, interactive=False)

    # ---- Tab 2 ----
    with gr.Tab("Play vs a model"):
        game_state = gr.State(new_human_game())
        with gr.Row():
            opponent = gr.Dropdown(AVAILABLE, value=AVAILABLE[0], label="Opponent")
            who_first = gr.Radio(["Me", "The model"], value="Me", label="Who goes first?")
        start_button = gr.Button("Start new game", variant="primary")
        status = gr.Markdown("Press 'Start new game'.")
        with gr.Row():
            column_buttons = [gr.Button(f"⬇ {c}", min_width=60) for c in range(1, COLS + 1)]
        play_board = gr.HTML(board_html(None))

    # ---- Tab 3 ----
    with gr.Tab("Leaderboard") as leaderboard_tab:
        table = gr.Dataframe(headers=LEADERBOARD_HEADERS, value=leaderboard_rows(),
                             interactive=False)
        with gr.Row():
            refresh_button = gr.Button("🔄 Refresh")
            round_button = gr.Button("🏁 Run a league round", variant="primary")
        with gr.Row():
            round_board = gr.HTML(board_html(None))
            round_log = gr.Textbox(label="League log", lines=16, interactive=False)
        with gr.Accordion("Danger zone", open=False):
            confirm_reset = gr.Checkbox(label="Yes, delete all ratings and games")
            reset_button = gr.Button("Reset league", variant="stop")
            reset_message = gr.Markdown()

    # ---- Connect buttons to functions ----
    watch_button.click(watch_match, inputs=[pick_x, pick_o],
                       outputs=[watch_board, watch_log, table])

    start_button.click(start_human_game, inputs=[opponent, who_first],
                       outputs=[play_board, status, game_state])
    for number, button in enumerate(column_buttons, start=1):
        button.click(make_column_handler(number),
                     inputs=[game_state], outputs=[play_board, status, game_state])

    refresh_button.click(leaderboard_rows, outputs=table)
    round_button.click(run_league_round, outputs=[round_board, round_log, table])
    reset_button.click(reset_clicked, inputs=confirm_reset, outputs=[table, reset_message])

    # Load the latest leaderboard when the page opens and whenever you
    # switch to the Leaderboard tab (your own games may have changed it).
    demo.load(leaderboard_rows, outputs=table)
    leaderboard_tab.select(leaderboard_rows, outputs=table)


if __name__ == "__main__":
    demo.launch()
