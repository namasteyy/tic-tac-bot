#!/usr/bin/env python3
"""Offline checks (no Cyberwave account needed): game logic, IK, vision maths."""
import json
import math

import _path  # noqa: F401
from tictacbot import game, vision
from tictacbot.config import load_settings
from tictacbot.kinematics import Unreachable, forward_topdown, solve_topdown


def test_game():
    b = list("RR.BB....")
    assert game.best_move(b, game.RED) == 2, "red should take the win"
    b = list("RR.B.....")
    assert game.best_move(b, game.BLUE) == 2, "blue should block"
    # perfect vs perfect is always a draw
    b = [game.EMPTY] * 9
    p = game.RED
    while game.winner(b) is None and not game.is_full(b):
        b[game.best_move(b, p)] = p
        p = game.other(p)
    assert game.winner(b) is None
    assert game.parse_cell("Move: b2") == 4


def test_ik():
    s = load_settings()
    for i in range(9):
        x, y = s.board.cell_xy(i)
        for z in (s.board.piece_height * 0.5, s.board.hover):
            pose = solve_topdown(x, y, z, s.geometry)
            fx, fy, fz = forward_topdown(pose, s.geometry)
            assert math.dist((x, y, z), (fx, fy, fz)) < 1e-6
    for x, y in s.board.red_tray + s.board.blue_tray:
        solve_topdown(x, y, s.board.hover, s.geometry)
    try:
        solve_topdown(1.0, 0, 0, s.geometry)
        raise AssertionError("should be unreachable")
    except Unreachable:
        pass


def test_vision():
    s = load_settings()
    b = s.board
    table = [(b.center[0] + 0.07, b.center[1] + 0.07), (b.center[0] + 0.07, b.center[1] - 0.07),
             (b.center[0] - 0.07, b.center[1] - 0.07), (b.center[0] - 0.07, b.center[1] + 0.07)]
    pix = [(100, 80), (500, 90), (520, 470), (90, 460)]
    h = vision.fit_homography(pix, table)
    for (u, v), (x, y) in zip(pix, table):
        tx, ty = vision.pixel_to_table(h, u, v)
        assert abs(tx - x) < 1e-6 and abs(ty - y) < 1e-6
    # A model answer for one red piece on the centre cell.
    u, v = vision.table_to_pixel(h, *b.cell_xy(4))
    out = json.dumps([{"point": [v / 640 * 1000, u / 640 * 1000], "label": "red cube"}])
    reds = vision.parse_points(out, 640, 640)
    state = vision.detections_to_board(reds, [], h, b)
    assert state[4] == game.RED and state.count(game.RED) == 1
    assert len(vision.parse_points({"points": [[500, 500]]}, 100, 100)) == 1
    assert vision.parse_points("```json\n[{\"point\": [1, 2]}]\n```", 10, 10)[0].u > 0


if __name__ == "__main__":
    for t in (test_game, test_ik, test_vision):
        t()
        print("ok ", t.__name__)
    print("All offline checks passed.")
