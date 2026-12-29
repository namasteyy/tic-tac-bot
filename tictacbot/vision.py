"""Seeing the board: camera frame -> VLM points -> table coordinates -> 3x3 grid.

The VLM is any model in Cyberwave's catalog that supports the
``detect_points`` structured task (Gemini Robotics-ER in the docs). Cyberwave
returns points as ``[y, x]`` normalised to 0-1000 with [0, 0] at the top-left.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from . import game
from .config import Board


# ---------------------------------------------------------------------------
# Homography (pixel -> table metres)
# ---------------------------------------------------------------------------

def fit_homography(pixels: Sequence[Tuple[float, float]],
                   table: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Direct linear transform from >= 4 pixel/table correspondences."""
    if len(pixels) < 4 or len(pixels) != len(table):
        raise ValueError("Need at least 4 matching pixel and table points")
    rows = []
    for (u, v), (x, y) in zip(pixels, table):
        rows.append([-u, -v, -1, 0, 0, 0, u * x, v * x, x])
        rows.append([0, 0, 0, -u, -v, -1, u * y, v * y, y])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def pixel_to_table(h: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    p = np.asarray(h) @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def table_to_pixel(h: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    p = np.linalg.inv(np.asarray(h)) @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


# ---------------------------------------------------------------------------
# Parsing model output
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    label: str
    u: float          # pixel x
    v: float          # pixel y
    xy: Optional[Tuple[float, float]] = None  # table metres, once mapped


def _as_obj(output: Any) -> Any:
    if isinstance(output, str):
        text = output.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.find("\n") + 1:] if "\n" in text else text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return output
    return output


def parse_points(output: Any, width: int, height: int,
                 default_label: str = "") -> List[Detection]:
    """Accept the shapes we have seen or expect for ``output_format="points"``.

    UNVERIFIED against a live response: print ``result.output`` once
    (``scripts/calibrate.py --probe`` does this) and adjust if it differs.
    Handles: ``[{"point": [y, x], "label": ...}]``, ``{"points": [...]}``,
    ``[[y, x], ...]`` and the same wrapped in a JSON string or code fence.
    """
    obj = _as_obj(output)
    if isinstance(obj, dict):
        for key in ("points", "detections", "results", "output"):
            if key in obj:
                obj = obj[key]
                break
    found: List[Detection] = []
    if not isinstance(obj, list):
        return found
    for item in obj:
        lab, pt = default_label, None
        if isinstance(item, dict):
            lab = str(item.get("label") or item.get("name") or default_label)
            pt = item.get("point") or item.get("points") or item.get("yx")
            if pt and isinstance(pt[0], (list, tuple)):
                pt = pt[0]
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pt = item
        if not pt or len(pt) != 2:
            continue
        y, x = float(pt[0]), float(pt[1])
        found.append(Detection(lab, u=x / 1000.0 * width, v=y / 1000.0 * height))
    return found


# ---------------------------------------------------------------------------
# The model wrapper
# ---------------------------------------------------------------------------

class VisionModel:
    """Thin wrapper over ``cw.models.playground(slug).run(...)``.

    Each call is a credit-metered cloud inference, so the game asks at most
    three questions per turn.
    """

    def __init__(self, cw: Any, model_slug: str, verbose: bool = False):
        self.handle = cw.models.playground(model_slug)
        self.verbose = verbose

    def _run(self, **kwargs: Any) -> Any:
        result = self.handle.run(**kwargs)
        status = getattr(result, "status", "completed")
        if status not in (None, "completed"):
            raise RuntimeError(
                f"Model run returned status {status!r}; this starter expects a "
                "synchronous result. See README > Troubleshooting."
            )
        if self.verbose:
            print("model output:", getattr(result, "output", result))
        return getattr(result, "output", None)

    def points(self, jpeg: bytes, what: str) -> List[Detection]:
        img = Image.open(io.BytesIO(jpeg))
        out = self._run(image=jpeg, prompt=what, structured_task="detect_points")
        return parse_points(out, img.width, img.height, default_label=what)

    def ask(self, jpeg: Optional[bytes], prompt: str) -> str:
        kwargs = {"prompt": prompt, "structured_task": "free"}
        if jpeg is not None:
            kwargs["image"] = jpeg
        out = self._run(**kwargs)
        return out if isinstance(out, str) else json.dumps(out)


# ---------------------------------------------------------------------------
# Board reading
# ---------------------------------------------------------------------------

RED_PROMPT = "red cubes"
BLUE_PROMPT = "blue cubes"


def nearest_cell(board: Board, x: float, y: float) -> Tuple[int, float]:
    best, best_d = -1, math.inf
    for i in range(9):
        cx, cy = board.cell_xy(i)
        d = math.hypot(x - cx, y - cy)
        if d < best_d:
            best, best_d = i, d
    return best, best_d


def detections_to_board(dets_red: Iterable[Detection], dets_blue: Iterable[Detection],
                        h: np.ndarray, board: Board) -> List[str]:
    """Pieces within 0.45 cell of a cell centre count; tray pieces are ignored."""
    state = [game.EMPTY] * 9
    for colour, dets in ((game.RED, dets_red), (game.BLUE, dets_blue)):
        for d in dets:
            d.xy = pixel_to_table(h, d.u, d.v)
            cell, dist = nearest_cell(board, *d.xy)
            if dist <= 0.45 * board.cell:
                state[cell] = colour
    return state


def read_board(model: VisionModel, jpeg: bytes, h: np.ndarray, board: Board):
    red = model.points(jpeg, RED_PROMPT)
    blue = model.points(jpeg, BLUE_PROMPT)
    return detections_to_board(red, blue, h, board), red + blue


# ---------------------------------------------------------------------------
# Pictures for the demo video
# ---------------------------------------------------------------------------

def annotate(jpeg: bytes, h: Optional[np.ndarray], board: Board,
             detections: Sequence[Detection], state: Sequence[str],
             caption: str, highlight: Optional[int] = None) -> Image.Image:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    draw = ImageDraw.Draw(img)
    if h is not None:
        for i in range(9):
            cx, cy = board.cell_xy(i)
            half = board.cell / 2
            corners = [table_to_pixel(h, cx + dx, cy + dy)
                       for dx, dy in ((half, half), (half, -half), (-half, -half), (-half, half))]
            colour = (255, 215, 0) if i == highlight else (255, 255, 255)
            draw.polygon(corners, outline=colour, width=4 if i == highlight else 1)
            u, v = table_to_pixel(h, cx, cy)
            draw.text((u - 8, v - 6), game.label(i), fill=(200, 200, 200))
    for d in detections:
        r = 7
        fill = (255, 60, 60) if "red" in d.label.lower() else (60, 140, 255)
        draw.ellipse([d.u - r, d.v - r, d.u + r, d.v + r], outline=fill, width=3)
    draw.rectangle([0, 0, img.width, 28], fill=(0, 0, 0))
    draw.text((8, 8), caption, fill=(255, 255, 255))
    return img
