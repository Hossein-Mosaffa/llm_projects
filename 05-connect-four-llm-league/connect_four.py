"""
connect_four.py

The Connect Four game itself: the board, dropping pieces, and checking
for a winner. No AI and no internet here, just plain Python rules.

Board layout:
    6 rows x 7 columns. Row 0 is the TOP row, row 5 is the BOTTOM row.
    Pieces "fall" to the lowest empty row in a column.
    Columns are numbered 1..7 for humans and LLMs (easier to read),
    but stored as 0..6 inside the code.
"""

ROWS = 6
COLS = 7
EMPTY = "."
PLAYER_PIECES = ("X", "O")   # X always moves first


class Board:
    """A Connect Four board."""

    def __init__(self) -> None:
        # A list of 6 rows, each row a list of 7 cells.
        self.grid = [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]
        # Every move played so far, as 1-based column numbers.
        self.moves: list[int] = []

    # -----------------------------------------------------------------------
    # Moves
    # -----------------------------------------------------------------------

    def legal_columns(self) -> list[int]:
        """Return the 1-based columns that still have space."""
        return [col + 1 for col in range(COLS) if self.grid[0][col] == EMPTY]

    def drop(self, column: int, piece: str) -> int:
        """
        Drop a piece into a 1-based column.
        Returns the row index where it landed.
        Raises ValueError if the move is not allowed.
        """
        if column not in self.legal_columns():
            raise ValueError(f"Column {column} is not a legal move.")

        col = column - 1
        # Start at the bottom row and go up until we find an empty cell.
        for row in range(ROWS - 1, -1, -1):
            if self.grid[row][col] == EMPTY:
                self.grid[row][col] = piece
                self.moves.append(column)
                return row

        # We should never get here because we checked legal_columns().
        raise ValueError(f"Column {column} is full.")

    # -----------------------------------------------------------------------
    # Game over checks
    # -----------------------------------------------------------------------

    def winner(self) -> str | None:
        """Return "X" or "O" if someone has four in a row, else None."""
        # The four directions we need to check from every cell:
        # right, down, down-right diagonal, down-left diagonal.
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for row in range(ROWS):
            for col in range(COLS):
                piece = self.grid[row][col]
                if piece == EMPTY:
                    continue
                for d_row, d_col in directions:
                    if self._four_in_a_row(row, col, d_row, d_col, piece):
                        return piece
        return None

    def _four_in_a_row(self, row: int, col: int, d_row: int, d_col: int, piece: str) -> bool:
        """Check 4 cells starting at (row, col) going in one direction."""
        for step in range(4):
            r = row + d_row * step
            c = col + d_col * step
            if not (0 <= r < ROWS and 0 <= c < COLS):
                return False
            if self.grid[r][c] != piece:
                return False
        return True

    def last_position(self) -> tuple[int, int] | tuple[None, None]:
        """(row, col) of the most recent piece, 0-based. (None, None) if empty."""
        if not self.moves:
            return None, None
        col = self.moves[-1] - 1
        # The newest piece in a column is the highest (smallest row number) one.
        for row in range(ROWS):
            if self.grid[row][col] != EMPTY:
                return row, col
        return None, None

    def is_full(self) -> bool:
        """True when no moves are left (a draw if nobody won)."""
        return len(self.legal_columns()) == 0

    # -----------------------------------------------------------------------
    # Display
    # -----------------------------------------------------------------------

    def to_text(self) -> str:
        """
        Return the board as plain text. This exact text is also what the
        LLMs see, so keep it simple and unambiguous.
        """
        lines = [" ".join(str(c) for c in range(1, COLS + 1))]
        for row in self.grid:
            lines.append(" ".join(row))
        return "\n".join(lines)


# Quick manual test: python connect_four.py
if __name__ == "__main__":
    board = Board()
    for column, piece in [(4, "X"), (4, "O"), (3, "X"), (5, "O"), (2, "X"), (1, "O"), (5, "X")]:
        board.drop(column, piece)
    print(board.to_text())
    print("Winner:", board.winner())
    print("Legal columns:", board.legal_columns())
