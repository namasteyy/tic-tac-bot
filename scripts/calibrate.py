#!/usr/bin/env python3
"""Step 3: teach the code where the board is in the camera image.

Needs MuJoCo running (camera frames don't exist in Playground).

    python scripts/calibrate.py --probe "red cubes"   # see the model's raw answer
    python scripts/calibrate.py --auto                # VLM finds the board's 4 corners
    python scripts/calibrate.py --pixels "212,140 618,138 640,520 190,522"

--pixels takes the board's OUTER corners in this order: far-left (A1 side),
far-right (A3 side), near-right (C3 side), near-left (C1 side), where "far"
means far from the arm. Open runs/calib_frame.jpg in any image viewer to read
the pixel positions. Afterwards check runs/calib_check.png: the drawn grid
should sit on the painted board.
"""
import argparse
import io

import numpy as np
from PIL import Image

import _path  # noqa: F401
from tictacbot import vision
from tictacbot.config import ROOT, load_settings
from tictacbot.robot import Camera, connect


def board_corners_table(b):
    cx, cy = b.center
    h = 1.5 * b.cell
    # far-left, far-right, near-right, near-left (far = +x, left = +y)
    return [(cx + h, cy + h), (cx + h, cy - h), (cx - h, cy - h), (cx - h, cy + h)]


def order_corners(pts):
    """Sort 4 pixel points into far-left, far-right, near-right, near-left.

    Assumes the camera looks down with the far edge of the table at the top of
    the image and the arm's left on the image's left. If your camera faces
    another way, use --pixels.
    """
    pts = sorted(pts, key=lambda p: p[1])
    top = sorted(pts[:2], key=lambda p: p[0])
    bottom = sorted(pts[2:], key=lambda p: p[0])
    return [top[0], top[1], bottom[1], bottom[0]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", metavar="PROMPT")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--pixels")
    args = ap.parse_args()

    s = load_settings()
    if not s.camera_twin:
        raise SystemExit("Set TTB_CAMERA_TWIN first.")
    cw = connect(s)  # MuJoCo
    jpeg = Camera(cw, s.camera_twin).jpeg()
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    (runs / "calib_frame.jpg").write_bytes(jpeg)
    img = Image.open(io.BytesIO(jpeg))
    print(f"Saved runs/calib_frame.jpg ({img.width}x{img.height})")

    model = vision.VisionModel(cw, s.vlm_model, verbose=True)
    if args.probe:
        dets = model.points(jpeg, args.probe)
        print("Parsed:", [(d.label, round(d.u), round(d.v)) for d in dets])
        vision.annotate(jpeg, None, s.board, dets, [], f"probe: {args.probe}").save(runs / "probe.png")
        print("Saved runs/probe.png")
        return

    if args.pixels:
        pix = [tuple(float(v) for v in p.split(",")) for p in args.pixels.split()]
    elif args.auto:
        dets = model.points(jpeg, "the four outer corners of the tic-tac-toe board")
        if len(dets) != 4:
            raise SystemExit(f"Model returned {len(dets)} corners, need 4. Use --pixels instead.")
        pix = order_corners([(d.u, d.v) for d in dets])
    else:
        raise SystemExit("Pass --auto or --pixels (see --help).")

    h = vision.fit_homography(pix, board_corners_table(s.board))
    s.homography = h.tolist()
    s.save_calibration()
    vision.annotate(jpeg, np.asarray(h), s.board, [], [], "calibration check").save(runs / "calib_check.png")
    print("Check runs/calib_check.png: the grid should line up with the board.")


if __name__ == "__main__":
    main()
