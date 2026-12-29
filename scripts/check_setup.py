#!/usr/bin/env python3
"""Step 1: prove the API key, environment, arm and camera all work.

Uses the free Playground runtime first (no credits), then, with --frame,
starts MuJoCo briefly to grab one camera frame to runs/check_frame.jpg.
"""
import argparse

import _path  # noqa: F401
from tictacbot.config import ROOT, load_settings
from tictacbot.robot import Arm, Camera, connect, stop_simulation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", action="store_true", help="also start MuJoCo and save one camera frame")
    args = ap.parse_args()
    s = load_settings()
    s.sim_minutes = 5

    cw = connect(s, mode="simulation" if args.frame else "playground")
    arm = Arm(cw, s)
    print("Arm twin:", arm.twin.uuid, arm.twin.name)
    print("Joints on the twin:", arm.twin.joints.list())
    print("Our mapping:", arm.names)

    if s.camera_twin:
        cam = Camera(cw, s.camera_twin)
        print("Camera twin:", cam.twin.uuid, cam.twin.name)
        if args.frame:
            out = ROOT / "runs" / "check_frame.jpg"
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(cam.jpeg())
            print("Saved", out)
    else:
        print("TTB_CAMERA_TWIN is not set yet; add an overhead camera in the editor.")

    if args.frame and s.environment_id:
        stop_simulation(cw, s.environment_id)
        print("Stopped the MuJoCo run.")


if __name__ == "__main__":
    main()
