#!/usr/bin/env python3
"""Step 2: learn how the twin's joints behave, then check the arm reaches the board.

Works in the free Playground runtime (watch the arm in the browser editor).

    python scripts/jog.py raw pan 30          # send 30 deg straight to the pan joint
    python scripts/jog.py raw lift -20
    python scripts/jog.py set pan --sign -1 --offset 0      # save a correction
    python scripts/jog.py home
    python scripts/jog.py reach               # hover over A1..C3, then both trays

What to look for with `raw`: pan +30 should turn the arm to ITS left (+y);
lift +20 should raise the upper arm; elbow -20 should fold the forearm down.
If a joint moves the other way, `set <joint> --sign -1`. If "0" isn't where the
model expects (upper arm horizontal for lift, straight for elbow, in line for
wrist), add the difference with --offset.
"""
import argparse
import time

import _path  # noqa: F401
from tictacbot import game
from tictacbot.config import load_settings
from tictacbot.robot import Arm, connect

KEYS = ["pan", "lift", "elbow", "wrist", "roll", "gripper"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("raw")
    r.add_argument("joint", choices=KEYS)
    r.add_argument("degrees", type=float)
    st = sub.add_parser("set")
    st.add_argument("joint", choices=KEYS)
    st.add_argument("--sign", type=float)
    st.add_argument("--offset", type=float)
    st.add_argument("--name", help="the twin's real joint name, if mapping by order was wrong")
    sub.add_parser("home")
    sub.add_parser("reach")
    ap.add_argument("--mode", default="playground", help="playground (free) or simulation (MuJoCo)")
    args = ap.parse_args()

    s = load_settings()
    if args.cmd == "set":
        cal = s.joints[args.joint]
        if args.sign is not None:
            cal.sign = args.sign
        if args.offset is not None:
            cal.offset = args.offset
        if args.name:
            cal.name = args.name
        s.save_calibration()
        print(args.joint, "->", cal)
        return

    cw = connect(s, mode=args.mode)
    arm = Arm(cw, s)
    if args.cmd == "raw":
        arm.twin.set_joints({arm.names[args.joint]: args.degrees}, degrees=True)
        time.sleep(1.0)
        print("Commanded; read-back (deg):", arm.read_degrees())
    elif args.cmd == "home":
        arm.home()
    elif args.cmd == "reach":
        arm.home()
        b = s.board
        for i in range(9):
            x, y = b.cell_xy(i)
            print(f"Over {game.label(i)} at ({x:.3f}, {y:.3f})")
            arm.go(x, y, b.hover)
            arm.go(x, y, b.piece_height + 0.005)
            arm.go(x, y, b.hover)
        for name, tray in (("red", b.red_tray), ("blue", b.blue_tray)):
            for j, (x, y) in enumerate(tray):
                print(f"Over {name} tray slot {j}")
                arm.go(x, y, b.hover)
        arm.home()


if __name__ == "__main__":
    main()
