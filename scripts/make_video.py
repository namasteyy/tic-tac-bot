#!/usr/bin/env python3
"""Turn a recorded game into a demo video (MP4, under 3 minutes).

Record a game first, with the simulator running:
    python scripts/play.py --no-vision --record --red minimax --blue random
    python scripts/stop_sim.py

Then make the video from the run folder it printed:
    python scripts/make_video.py runs/20261229-101500
    python scripts/make_video.py runs/20261229-101500 --repo github.com/you/tic-tac-bot

The video is: three title cards (what it is, the problem, how it works),
the real overhead-camera footage from the run with a caption for each turn,
and an end card with the result. Footage plays at 2x by default and is sped
up further if needed to stay under --max-seconds.

Needs: pip install imageio imageio-ffmpeg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 24
BG = (12, 18, 28)
FG = (235, 240, 245)
ACCENT = (64, 200, 230)
MUTED = (150, 165, 180)


def font(size: int, bold: bool = False):
    names = (["Arial Bold.ttf", "Arial-BoldMT.ttf", "DejaVuSans-Bold.ttf", "Helvetica.ttc"] if bold
             else ["Arial.ttf", "ArialMT.ttf", "DejaVuSans.ttf", "Helvetica.ttc"])
    dirs = ["", "/System/Library/Fonts/Supplemental/", "/System/Library/Fonts/", "/Library/Fonts/",
            "/usr/share/fonts/truetype/dejavu/", "C:/Windows/Fonts/"]
    for d in dirs:
        for n in names:
            try:
                return ImageFont.truetype(d + n, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def wrap(draw, text, fnt, width):
    lines, line = [], ""
    for word in text.split():
        test = (line + " " + word).strip()
        if draw.textlength(test, font=fnt) <= width:
            line = test
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def card(title: str, body: list[str], footer: str = "") -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    tf, bf, ff = font(64, True), font(34), font(24)
    y = 150
    d.text((100, y), title, font=tf, fill=ACCENT)
    y += 110
    for para in body:
        for ln in wrap(d, para, bf, W - 200):
            d.text((100, y), ln, font=bf, fill=FG)
            y += 48
        y += 18
    if footer:
        d.text((100, H - 80), footer, font=ff, fill=MUTED)
    return img


def footage_frame(jpeg_path: Path, caption: str, label: str) -> Image.Image:
    src = Image.open(jpeg_path).convert("RGB")
    bar = 110
    scale = min(W / src.width, (H - bar) / src.height)
    src = src.resize((max(1, int(src.width * scale)), max(1, int(src.height * scale))), Image.LANCZOS)
    img = Image.new("RGB", (W, H), BG)
    img.paste(src, ((W - src.width) // 2, (H - bar - src.height) // 2))
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - bar, W, H], fill=(20, 28, 40))
    d.text((40, H - bar + 22), caption[:90], font=font(34, True), fill=FG)
    d.text((40, H - bar + 68), label, font=font(22), fill=MUTED)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="the runs/<time> folder that play.py --record printed")
    ap.add_argument("--out", type=Path, help="output file (default: <run_dir>/tic-tac-bot-demo.mp4)")
    ap.add_argument("--speed", type=float, default=2.0, help="footage speed-up (default 2x)")
    ap.add_argument("--max-seconds", type=float, default=170, help="keep the whole video under this")
    ap.add_argument("--repo", default="", help="code link to show on the end card")
    args = ap.parse_args()

    try:
        import imageio.v2 as imageio
    except ImportError:
        sys.exit("Needs imageio: pip install imageio imageio-ffmpeg")

    frames_dir = args.run_dir / "frames"
    log = frames_dir / "frames.jsonl"
    if not log.exists():
        sys.exit(f"No recorded frames in {frames_dir}. Run play.py with --record first.")
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if (frames_dir / r["frame"]).exists()]
    if not rows:
        sys.exit("The recording has no frames.")

    result = ""
    game_log = args.run_dir / "log.jsonl"
    no_vision = True
    if game_log.exists():
        for line in game_log.read_text().splitlines():
            rec = json.loads(line)
            result = rec.get("result", result)
    if any(Path(args.run_dir).glob("turn_*_plan.png")):
        no_vision = False

    how = ["Each turn: the overhead camera shows the board, a brain picks the move "
           "(here, perfect minimax), inverse kinematics turns the cell into joint angles, "
           "and the arm picks a cube from its tray and places it."]
    if no_vision:
        how.append("This run is in no-vision mode: the vision model (Gemini Robotics ER) was "
                   "unavailable on my account, so the robot keeps track of the board itself.")
    else:
        how.append("A vision model (Gemini Robotics ER) finds the cubes in the picture and a "
                   "homography maps them onto the 3x3 board, then the robot checks each move.")
    intro = [
        (card("Tic-Tac-Bot", ["An SO-101 robot arm that plays tic-tac-toe in Cyberwave's "
                              "MuJoCo simulator."], "Cyberwave Builders Program, Cohort 3, Simulation Track"), 3.5),
        (card("The problem", ["Real robots are rarely told exactly where things are.",
                              "Tic-Tac-Bot is built to read the board from an overhead camera, "
                              "decide a move, place a piece and check its own work."]), 5.0),
        (card("How it works", how), 7.0),
    ]
    end_body = [result or "Game over."]
    if args.repo:
        end_body.append(f"Code: {args.repo}")
    end_body.append("Built on Cyberwave.")
    outro = [(card("Result", end_body), 4.0)]

    fixed = sum(s for _, s in intro + outro)
    real_span = max(rows[-1]["t"] - rows[0]["t"], 0.5 * len(rows))
    speed = max(args.speed, real_span / max(10.0, args.max_seconds - fixed))
    per_frame = max(1, round(FPS * (real_span / len(rows)) / speed))

    out = args.out or (args.run_dir / "tic-tac-bot-demo.mp4")
    writer = imageio.get_writer(str(out), fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    for img, secs in intro:
        a = np.asarray(img)
        for _ in range(int(secs * FPS)):
            writer.append_data(a)
    label = f"Real footage from Cyberwave's MuJoCo simulator, overhead camera, {speed:.1f}x speed"
    for r in rows:
        a = np.asarray(footage_frame(frames_dir / r["frame"], r["caption"], label))
        for _ in range(per_frame):
            writer.append_data(a)
    for img, secs in outro:
        a = np.asarray(img)
        for _ in range(int(secs * FPS)):
            writer.append_data(a)
    writer.close()
    total = fixed + len(rows) * per_frame / FPS
    print(f"Wrote {out} ({total:.0f} s, footage at {speed:.1f}x).")


if __name__ == "__main__":
    main()
