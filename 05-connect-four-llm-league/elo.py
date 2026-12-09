"""
elo.py

The Elo rating system, the same idea chess uses.

Every player starts at 1500. After each game:
  1. Work out how likely each player was to win (the "expected score"),
     based on the gap between their ratings.
  2. Compare that with what actually happened (1 = win, 0.5 = draw, 0 = loss).
  3. Move each rating by K * (actual - expected).

Beating a stronger player earns you many points. Beating a weaker
player earns you only a few. The two players always gain/lose the
same amount, so points are just moved from one to the other.
"""

STARTING_RATING = 1500.0

# K controls how fast ratings move. 32 is a common choice for new players.
# Bigger K = ratings jump more after each game.
K_FACTOR = 32


def expected_score(rating_a: float, rating_b: float) -> float:
    """Probability-like chance that A beats B (between 0 and 1)."""
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def update_ratings(rating_a: float, rating_b: float, score_a: float) -> tuple[float, float]:
    """
    Return the new (rating_a, rating_b) after one game.

    score_a is A's result: 1.0 for a win, 0.5 for a draw, 0.0 for a loss.
    """
    expected_a = expected_score(rating_a, rating_b)
    change = K_FACTOR * (score_a - expected_a)
    return rating_a + change, rating_b - change


# Quick manual test: python elo.py
if __name__ == "__main__":
    print("Equal players, A wins:", update_ratings(1500, 1500, 1.0))
    print("Underdog A (1400) beats 1600:", update_ratings(1400, 1600, 1.0))
    print("Favourite A (1600) beats 1400:", update_ratings(1600, 1400, 1.0))
    print("Draw between 1500 and 1500:", update_ratings(1500, 1500, 0.5))
