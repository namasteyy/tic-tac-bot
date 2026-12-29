"""Who decides the next move. The arm doesn't care which brain is playing."""

from __future__ import annotations

import random
from typing import Any, List, Optional, Sequence

from . import game


class Brain:
    name = "brain"
    note: str = ""  # one line of "thinking" shown on screen for the video

    def choose(self, board: Sequence[str], me: str, jpeg: Optional[bytes]) -> int:
        raise NotImplementedError


class MinimaxBrain(Brain):
    name = "Minimax (perfect play)"

    def choose(self, board, me, jpeg):
        move = game.best_move(board, me)
        self.note = f"searched every game; {game.label(move)} never loses"
        return move


class RandomBrain(Brain):
    name = "Random"

    def choose(self, board, me, jpeg):
        move = random.choice(game.legal_moves(board))
        self.note = "picked at random"
        return move


class HumanBrain(Brain):
    name = "Human"

    def choose(self, board, me, jpeg):
        legal = game.legal_moves(board)
        while True:
            text = input(f"Your move ({' '.join(game.label(i) for i in legal)}): ")
            move = game.parse_cell(text)
            if move in legal:
                self.note = "your call"
                return move
            print("That square isn't free. Try a label like B2.")


class VLMBrain(Brain):
    """Lets the vision-language model play from the camera image.

    It sees the same overhead picture we do and must answer with a square.
    Illegal or unreadable answers fall back to a random legal move and are
    counted, which makes a fun stat for the demo ("Gemini vs perfect play").
    """

    name = "VLM"

    def __init__(self, model: Any, model_name: str = "VLM"):
        self.model = model
        self.name = model_name
        self.mistakes = 0

    def choose(self, board, me, jpeg):
        colour = "red" if me == game.RED else "blue"
        legal = [game.label(i) for i in game.legal_moves(board)]
        prompt = (
            f"You are playing tic-tac-toe as the {colour} cubes on the board in this "
            "overhead image. Rows are A (far from the robot arm) to C (near), "
            "columns 1 (left in the image) to 3 (right). "
            f"Free squares: {', '.join(legal)}. "
            "Win if you can, otherwise block, otherwise play well. "
            "Reply with one short sentence of reasoning, then the square on its "
            "own line, like:\nReason: ...\nMove: B2"
        )
        answer = self.model.ask(jpeg, prompt)
        move = None
        for line in reversed(answer.splitlines()):
            if "move" in line.lower():
                move = game.parse_cell(line.split(":", 1)[-1])
                break
        if move is None:
            move = game.parse_cell(answer)
        reason = next((l.split(":", 1)[-1].strip() for l in answer.splitlines()
                       if l.lower().startswith("reason")), "")
        if move not in game.legal_moves(board):
            self.mistakes += 1
            move = random.choice(game.legal_moves(board))
            self.note = f"answer unusable ({answer[:60]!r}); random fallback"
        else:
            self.note = reason[:90] or "chose by looking at the board"
        return move


def make(kind: str, model: Any = None, model_name: str = "VLM") -> Brain:
    kind = kind.lower()
    if kind == "minimax":
        return MinimaxBrain()
    if kind == "random":
        return RandomBrain()
    if kind == "human":
        return HumanBrain()
    if kind == "vlm":
        if model is None:
            raise ValueError("The VLM brain needs a connection to Cyberwave (not --dry-run)")
        return VLMBrain(model, model_name)
    raise ValueError(f"Unknown brain {kind!r}; use minimax, vlm, human or random")
