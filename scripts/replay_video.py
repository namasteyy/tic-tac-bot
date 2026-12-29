#!/usr/bin/env python3
"""Animated top-down replay of a Tic-Tac-Bot game, drawn from the project's
own game logic and inverse kinematics. It needs no Cyberwave account.

This is NOT footage from Cyberwave's simulator, and every frame says so.
Use it to explain how the robot plans its moves; use make_video.py for real
simulator footage.

    python scripts/replay_video.py                       # minimax vs random, seed 7
    python scripts/replay_video.py --seed 3 --out replay.mp4

Needs: pip install imageio imageio-ffmpeg
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from tictacbot import brains, game  # noqa: E402
from tictacbot.config import ArmGeometry, Board  # noqa: E402
from tictacbot.kinematics import Unreachable, solve_topdown  # noqa: E402
from make_video import BG, FG, ACCENT, MUTED, FPS, W, H, card, font  # noqa: E402

RED_C, BLUE_C = (220, 70, 70), (70, 120, 230)
TABLE = (32, 40, 52)
VIEW_W = 780
SCALE = 1500  # pixels per metre in the table view
ORIGIN = (20 + (VIEW_W - 20) // 2, H - 150)  # arm base on screen, bottom centre
LABEL = "Animated replay from Tic-Tac-Bot's own planner and IK. Not Cyberwave simulator footage."


def to_px(x: float, y: float):
    # As the overhead camera sees it: +x (forward from the arm) points up the
    # screen and +y (the arm's left) points left, so row A is at the top.
    return ORIGIN[0] - y * SCALE, ORIGIN[1] - x * SCALE


def arm_points(x, y, z, g: ArmGeometry):
    p = solve_topdown(x, y, z, g)
    pan = math.radians(p.pan)
    l1 = math.radians(p.lift)
    l2 = math.radians(p.lift + p.elbow)
    r_el = g.upper_arm * math.cos(l1)
    r_wr = r_el + g.forearm * math.cos(l2)
    def at(r):
        return to_px(r * math.cos(pan), r * math.sin(pan))
    return at(0.0), at(r_el), at(r_wr), to_px(x, y), p


def draw_frame(board: Board, g: ArmGeometry, state, trays, tool_xyz, held, caption, sub, turn_text):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([20, 70, VIEW_W, H - 100], fill=TABLE)
    # board
    half = 1.5 * board.cell
    cx, cy = board.center
    x0, y0 = to_px(cx + half, cy + half)
    x1, y1 = to_px(cx - half, cy - half)
    d.rectangle([x0, y0, x1, y1], fill=(225, 228, 232))
    for k in (1, 2):
        xa = x0 + k * (x1 - x0) / 3
        ya = y0 + k * (y1 - y0) / 3
        d.line([xa, y0, xa, y1], fill=(60, 60, 60), width=3)
        d.line([x0, ya, x1, ya], fill=(60, 60, 60), width=3)
    s = board.piece_height * SCALE / 2
    def cube(px, py, colour, lift=0.0):
        k = 1 + lift * 2
        d.rectangle([px - s * k, py - s * k, px + s * k, py + s * k], fill=colour, outline=(20, 20, 20))
    for i, v in enumerate(state):
        if v != game.EMPTY:
            cube(*to_px(*board.cell_xy(i)), RED_C if v == game.RED else BLUE_C)
    for colour, slots in trays.items():
        for (tx, ty) in slots:
            cube(*to_px(tx, ty), RED_C if colour == game.RED else BLUE_C)
    # arm
    base, elbow, wrist, tip, pose = arm_points(*tool_xyz, g)
    d.ellipse([base[0] - 22, base[1] - 22, base[0] + 22, base[1] + 22], fill=(90, 100, 115))
    d.line([base, elbow], fill=(240, 170, 60), width=16)
    d.line([elbow, wrist], fill=(250, 200, 90), width=12)
    d.line([wrist, tip], fill=(200, 200, 200), width=6)
    for p_ in (elbow, wrist):
        d.ellipse([p_[0] - 8, p_[1] - 8, p_[0] + 8, p_[1] + 8], fill=(40, 40, 40))
    if held:
        cube(tip[0], tip[1], RED_C if held == game.RED else BLUE_C, lift=max(0.0, tool_xyz[2] - 0.01))
    # side panel
    px = VIEW_W + 40
    d.text((px, 80), "Tic-Tac-Bot", font=font(40, True), fill=ACCENT)
    d.text((px, 140), turn_text, font=font(26, True), fill=FG)
    lines = game.render(state).splitlines()
    y = 190
    for ln in lines:
        d.text((px + 20, y), ln.replace("R", "X").replace("B", "O"), font=font(30), fill=FG)
        y += 38
    y += 20
    d.text((px, y), "Joint angles (IK):", font=font(22, True), fill=MUTED)
    y += 32
    for name, val in pose.as_dict().items():
        d.text((px, y), f"{name:>6}: {val:7.1f} deg", font=font(22), fill=FG)
        y += 30
    # captions
    d.rectangle([0, H - 100, W, H], fill=(20, 28, 40))
    d.text((30, H - 92), caption[:80], font=font(30, True), fill=FG)
    d.text((30, H - 50), sub[:110], font=font(20), fill=MUTED)
    d.rectangle([0, 0, W, 56], fill=(60, 45, 15))
    d.text((24, 14), LABEL, font=font(22, True), fill=(255, 220, 150))
    return np.asarray(img)


def lerp(a, b, t):
    return tuple(ai + (bi - ai) * t for ai, bi in zip(a, b))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "tic-tac-bot-replay.mp4")
    ap.add_argument("--no-intro", action="store_true", help="skip the title cards")
    args = ap.parse_args()
    try:
        import imageio.v2 as imageio
    except ImportError:
        sys.exit("Needs imageio: pip install imageio imageio-ffmpeg")

    random.seed(args.seed)
    board, g = Board(), ArmGeometry()
    players = {game.RED: brains.MinimaxBrain(), game.BLUE: brains.RandomBrain()}
    state = [game.EMPTY] * 9
    trays = {game.RED: list(board.red_tray), game.BLUE: list(board.blue_tray)}
    home = (0.12, 0.0, 0.12)
    hover = board.hover + board.piece_height
    writer = imageio.get_writer(str(args.out), fps=FPS, codec="libx264", quality=8, macro_block_size=8)

    def hold(img_arr, secs):
        for _ in range(int(secs * FPS)):
            writer.append_data(img_arr)

    if not args.no_intro:
        hold(np.asarray(card("Tic-Tac-Bot", ["An SO-101 robot arm that plays tic-tac-toe in "
                                             "Cyberwave's MuJoCo simulator."],
                             "Cyberwave Builders Program, Cohort 3, Simulation Track")), 3.5)
        hold(np.asarray(card("The problem", ["Real robots are rarely told exactly where things are.",
                                             "Tic-Tac-Bot is built to read the board from an overhead "
                                             "camera, decide a move, place a piece and check its own work."])), 5)
        hold(np.asarray(card("How it works", [
            "A camera picture goes to a vision model (Gemini Robotics ER), and a homography maps the "
            "cubes onto the 3x3 board.",
            "A brain picks the move, inverse kinematics turns the cell into joint angles, and the arm "
            "picks a cube from its tray and places it.",
            "The next part is an animated replay drawn from the project's own game logic and IK, "
            "not simulator footage."])), 8)

    def move(a, b, secs, held, caption, sub, turn_text):
        n = max(1, int(secs * FPS))
        for i in range(n):
            t = (i + 1) / n
            t = t * t * (3 - 2 * t)
            try:
                writer.append_data(draw_frame(board, g, state, trays, lerp(a, b, t), held,
                                              caption, sub, turn_text))
            except Unreachable:
                pass

    pos = home
    turn = 0
    while game.winner(state) is None and not game.is_full(state):
        turn += 1
        me = game.whose_turn(state)
        brain = players[me]
        cell = brain.choose(state, me, None)
        colour = "Red (X)" if me == game.RED else "Blue (O)"
        cap = f"Turn {turn}: {colour}, {brain.name}, plays {game.label(cell)}"
        sub = brain.note
        tt = f"Turn {turn}"
        src = trays[me].pop(0)
        dst = board.cell_xy(cell)
        z_pick = board.piece_height / 2
        move(pos, (*src, hover), 0.9, None, cap, sub, tt)
        move((*src, hover), (*src, z_pick), 0.4, None, cap, "lowering to pick", tt)
        move((*src, z_pick), (*src, hover), 0.4, me, cap, "gripper closed, lifting", tt)
        move((*src, hover), (*dst, hover), 1.0, me, cap, f"carrying to {game.label(cell)}", tt)
        move((*dst, hover), (*dst, z_pick), 0.4, me, cap, "placing", tt)
        state[cell] = me
        move((*dst, z_pick), home, 0.8, None, cap, "back to home", tt)
        pos = home
        writer.append_data(draw_frame(board, g, state, trays, home, None, cap, "checking the board", tt))
        hold(draw_frame(board, g, state, trays, home, None, cap, "checking the board", tt), 0.6)

    w = game.winner(state)
    result = "Draw" if w is None else f"{'Red (X)' if w == game.RED else 'Blue (O)'} wins"
    hold(draw_frame(board, g, state, trays, home, None, result, "game over", "Result"), 2.5)
    hold(np.asarray(card("Result", [f"{result} ({players[w].name if w else 'nobody'}).",
                                    "That was an animated replay of the planner. The same code drives "
                                    "the SO-101 in Cyberwave's MuJoCo simulator.",
                                    "Built on Cyberwave."])), 4)
    writer.close()
    print(f"Wrote {args.out}: {result}")


if __name__ == "__main__":
    main()
