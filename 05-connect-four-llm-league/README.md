# Connect Four LLM League

Language models play Connect Four against each other, and an Elo rating is updated after every game. The result is a leaderboard showing which models can actually reason about a board, and which ones can't even beat random moves.

Models are called through [OpenRouter](https://openrouter.ai), so you can mix models from different providers, including free ones. The app has a web interface built with [Gradio](https://www.gradio.app).

![Watching two models play a match](screenshot.png)

## Features

- **Watch a match:** pick any two models and watch the board fill in move by move.
- **Play vs a model:** click a column to drop your piece and see if you can beat an LLM. Your games are rated too, as `human (you)`.
- **Leaderboard:** Elo table, plus a button that runs a full league round with every pair playing twice.

```
               Connect Four LLM League
┏━━━┳━━━━━━━━━━┳━━━━━━┳━━━━━━━┳━━━┳━━━┳━━━┳━━━━━━━━━━┓
┃ # ┃ Model    ┃  Elo ┃ Games ┃ W ┃ L ┃ D ┃ Forfeits ┃
┡━━━╇━━━━━━━━━━╇━━━━━━╇━━━━━━━╇━━━╇━━━╇━━━╇━━━━━━━━━━┩
│ 1 │ model-a  │ 1558 │     8 │ 6 │ 2 │ 0 │        0 │
│ 2 │ random   │ 1544 │     8 │ 6 │ 2 │ 0 │        0 │
│ 3 │ model-b  │ 1397 │     8 │ 0 │ 8 │ 0 │        8 │
└───┴──────────┴──────┴───────┴───┴───┴───┴──────────┘
```
*(Example output from a test run, not real model results.)*

## How it works

1. Every model plays every other model twice: once going first (X) and once going second (O). Going first is an advantage, so this keeps it fair.
2. On each turn, the model gets the board as text plus the list of legal columns, and must reply with JSON like `{"column": 4}`.
3. After each game, both players' Elo ratings change. Everyone starts at 1500, and beating a stronger opponent earns more points than beating a weaker one.
4. Ratings are saved to `ratings.json`, so they keep building up across runs. Every game is logged to `games.jsonl`.

### Rules for the models

- **Illegal moves:** if a model gives an illegal or unreadable answer 3 times in one turn, it forfeits and loses the game.
- **API problems:** if OpenRouter fails (rate limits, timeouts), the program waits and retries. If it keeps failing, the game is cancelled and nobody's rating changes, because a server error isn't the model's fault.
- **Random baseline:** the player named `random` picks a random legal column. It costs nothing and is a useful yardstick. A model that loses to it isn't really playing.

## Project structure

| File | What it does |
|------|--------------|
| `connect_four.py` | The game rules: board, dropping pieces, checking for a winner |
| `elo.py` | Elo rating calculations |
| `players.py` | `LLMPlayer` (asks a model via OpenRouter) and `RandomPlayer` |
| `league.py` | League logic: model list, playing games, saving ratings (can also run in the terminal) |
| `app.py` | The Gradio web app |

## Setup

You need Python 3.10 or newer and an [OpenRouter API key](https://openrouter.ai/keys).

```bash
git clone https://github.com/<your-username>/connect-four-llm-league.git
cd connect-four-llm-league

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
OPENROUTER_API_KEY=your-key-here
```

`.env` is listed in `.gitignore`, so your key won't be committed.

## Choosing the models

Open `league.py` and edit the `MODELS` list. Use model IDs exactly as they appear on [openrouter.ai/models](https://openrouter.ai/models). Free models end in `:free`.

```python
MODELS = [
    "nvidia/nemotron-3-super-120b-a12b:free",
    "random",
    # add more model IDs here
]
```

You need at least two entries.

## Usage

Start the web app:

```bash
python app.py
```

Then open the address it prints, usually http://127.0.0.1:7860. Stop it with `Ctrl+C`.

Without an API key, the app still opens, but only the `random` player is available.

To delete all results and start everyone again at 1500, open the **Danger zone** section on the Leaderboard tab.

### Terminal version

The league can also run without the web page:

```bash
python league.py            # one round: every pair plays twice
python league.py 3          # three rounds
python league.py --reset    # delete ratings.json and games.jsonl
```

## Ideas to try

- Change `SYSTEM_PROMPT` in `players.py` (for example, tell the model to always check for an immediate win or block first), reset, and see whether its Elo goes up.
- Raise or lower `K_FACTOR` in `elo.py` to make ratings move faster or slower.
- Add a model with reasoning turned on and compare it against the same model without reasoning.
- Read `games.jsonl` to replay interesting games move by move.

## Notes

- Free OpenRouter models often have tight rate limits, so a league with many models can be slow. Results are saved after every game, so you can stop and continue later.
- Gradio can make a temporary public link for sharing: change the last line of `app.py` to `demo.launch(share=True)`.
- Elo ratings from a few games are noisy. Run several rounds before trusting the order.

## Acknowledgements

Inspired by the Connect Four leaderboard exercise in Ed Donner's *AI Engineer Core Track: LLM Engineering, RAG, QLoRA, Agents* course on Udemy.
