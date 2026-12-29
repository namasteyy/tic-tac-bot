"""Tic-tac-toe rules and a perfect-play minimax opponent. No robot code here."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Sequence

EMPTY, RED, BLUE = ".", "R", "B"
LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
    (0, 4, 8), (2, 4, 6),             # diagonals
]
LABELS = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"]


def other(player: str) -> str:
    return BLUE if player == RED else RED


def label(index: int) -> str:
    return LABELS[index]


def parse_cell(text: str) -> Optional[int]:
    """Accepts 'B2', 'b2', '5' (1-9) or a sentence that contains a label."""
    t = text.strip().upper()
    if t.isdigit() and 1 <= int(t) <= 9:
        return int(t) - 1
    for i, lab in enumerate(LABELS):
        if lab in t:
            return i
    return None


def winner(board: Sequence[str]) -> Optional[str]:
    for a, b, c in LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def winning_line(board: Sequence[str]) -> Optional[tuple]:
    for line in LINES:
        a, b, c = line
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return line
    return None


def is_full(board: Sequence[str]) -> bool:
    return all(c != EMPTY for c in board)


def legal_moves(board: Sequence[str]) -> List[int]:
    return [i for i, c in enumerate(board) if c == EMPTY]


def whose_turn(board: Sequence[str], first: str = RED) -> str:
    reds, blues = board.count(RED), board.count(BLUE)
    if first == RED:
        return RED if reds == blues else BLUE
    return BLUE if blues == reds else RED


def is_consistent(board: Sequence[str], first: str = RED) -> bool:
    """A board the camera reads should never have impossible piece counts."""
    f, s = board.count(first), board.count(other(first))
    return f - s in (0, 1)


@lru_cache(maxsize=None)
def _score(board: str, to_move: str, me: str) -> int:
    w = winner(board)
    if w == me:
        return 10
    if w is not None:
        return -10
    if EMPTY not in board:
        return 0
    scores = []
    for m in legal_moves(board):
        nxt = board[:m] + to_move + board[m + 1:]
        s = _score(nxt, other(to_move), me)
        # Prefer faster wins and slower losses.
        s = s - 1 if s > 0 else (s + 1 if s < 0 else 0)
        scores.append(s)
    return max(scores) if to_move == me else min(scores)


def best_move(board: Sequence[str], me: str) -> int:
    """Perfect play. Ties broken centre > corners > edges, which looks natural."""
    b = "".join(board)
    preference = [4, 0, 2, 6, 8, 1, 3, 5, 7]
    best, best_score = None, -999
    for m in sorted(legal_moves(b), key=preference.index):
        s = _score(b[:m] + me + b[m + 1:], other(me), me)
        if s > best_score:
            best, best_score = m, s
    if best is None:
        raise ValueError("No legal moves left")
    return best


def render(board: Sequence[str]) -> str:
    sym = {EMPTY: " ", RED: "X", BLUE: "O"}
    rows = []
    for r in range(3):
        rows.append(" " + " | ".join(sym[board[r * 3 + c]] for c in range(3)))
    return "\n---+---+---\n".join(rows)
