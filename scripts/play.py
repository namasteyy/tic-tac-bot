#!/usr/bin/env python3
"""Play a game of tic-tac-toe with the SO-101 in Cyberwave's simulator.

Each turn: look (camera + VLM) -> think (a brain) -> act (pick and place)
-> look again to check the piece landed. Pictures of every turn go to runs/
for the demo video.

Examples:
    python scripts/play.py --dry-run                     # no Cyberwave, checks the loop
    python scripts/play.py --red minimax --blue human    # you vs the robot
    python scripts/play.py --red minimax --blue vlm      # perfect play vs Gemini's eyes
    python scripts/play.py --point-only ...              # hover instead of grasp
    python scripts/play.py --no-vision --record --red minimax --blue random
                                                         # also films the camera for the demo video
                                                         # no model calls: the robot keeps
                                                         # score itself, camera frames still saved
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tictacbot import brains, game, vision  # noqa: E402
from tictacbot.config import load_settings  # noqa: E402


class FakeWorld:
    """Stands in for camera, VLM and arm so the loop can be tested offline."""

    def __init__(self):
        self.board = [game.EMPTY] * 9

    def look(self):
        return b"", list(self.board), []

    def place(self, colour, cell, tray_slot):
        self.board[cell] = colour


class CyberwaveWorld:
    def __init__(self, settings, point_only=False, verbose=False, no_vision=False):
        from tictacbot.robot import Arm, Camera, connect

        self.no_vision = no_vision
        if not settings.camera_twin and not no_vision:
            sys.exit("Set TTB_CAMERA_TWIN to the overhead camera's twin id (see README).")
        if settings.homography is None and not no_vision:
            sys.exit("No calibration yet. Run scripts/calibrate.py first (or use --no-vision).")
        self.s = settings
        self.cw = connect(settings)
        self.camera = Camera(self.cw, settings.camera_twin) if settings.camera_twin else None
        self.arm = Arm(self.cw, settings)
        self.model = None if no_vision else vision.VisionModel(self.cw, settings.vlm_model, verbose=verbose)
        self.h = None if settings.homography is None else np.asarray(settings.homography)
        self.point_only = point_only
        self.board = [game.EMPTY] * 9   # the robot's own record, used when there's no vision
        self.arm.home()

    def look(self):
        if self.no_vision:
            jpeg = b""
            if self.camera is not None:
                try:
                    jpeg = self.camera.jpeg()
                except Exception as e:  # frames are B-roll only here; carry on without them
                    print(f"No camera frame this turn ({e}).")
            return jpeg, list(self.board), []
        jpeg = self.camera.jpeg()
        state, dets = vision.read_board(self.model, jpeg, self.h, self.s.board)
        return jpeg, state, dets

    def place(self, colour, cell, tray_slot):
        tray = self.s.board.red_tray if colour == game.RED else self.s.board.blue_tray
        dst = self.s.board.cell_xy(cell)
        if self.point_only or tray_slot >= len(tray):
            if tray_slot >= len(tray):
                print("Tray is empty; pointing at the cell instead.")
            self.arm.point_at(dst)
        else:
            self.arm.pick_and_place(tray[tray_slot], dst)
        self.board[cell] = colour
        self.arm.home()
        off = self.arm.verify()
        if off:
            print(f"Warning: joints {off} did not reach their targets.")

    def celebrate(self):
        for roll in (40, -40, 40, 0):
            self.arm.command({"roll": roll})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--red", default="minimax", help="minimax | vlm | human | random (red moves first)")
    ap.add_argument("--blue", default="human")
    ap.add_argument("--dry-run", action="store_true", help="no Cyberwave calls at all")
    ap.add_argument("--point-only", action="store_true", help="hover over the cell instead of grasping")
    ap.add_argument("--verbose", action="store_true", help="print raw model output")
    ap.add_argument("--record", action="store_true",
                    help="film the overhead camera every 0.5 s into runs/<time>/frames for make_video.py")
    ap.add_argument("--no-vision", action="store_true",
                    help="make no model calls: the robot tracks the board itself (minimax/random/human only)")
    args = ap.parse_args()

    if args.no_vision and "vlm" in (args.red, args.blue):
        sys.exit("--no-vision can't use the vlm player; pick minimax, random or human.")
    s = load_settings()
    world = FakeWorld() if args.dry_run else CyberwaveWorld(s, args.point_only, args.verbose, args.no_vision)
    model = None if args.dry_run else world.model
    vlm_name = s.vlm_model.split("/")[-1]
    players = {
        game.RED: brains.make(args.red, model, vlm_name),
        game.BLUE: brains.make(args.blue, model, vlm_name),
    }
    if args.dry_run and isinstance(players[game.BLUE], brains.HumanBrain) and not sys.stdin.isatty():
        players[game.BLUE] = brains.RandomBrain()

    run_dir = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = (run_dir / "log.jsonl").open("w")
    tracked = [game.EMPTY] * 9
    used = {game.RED: 0, game.BLUE: 0}

    recorder = None
    if args.record and not args.dry_run and getattr(world, "camera", None) is not None:
        from tictacbot.recorder import FrameRecorder
        recorder = FrameRecorder(world.camera, run_dir / "frames")
        recorder.caption = f"Red: {players[game.RED].name}  vs  Blue: {players[game.BLUE].name}"
        recorder.start()
        time.sleep(2)
    elif args.record:
        print("--record needs the camera twin (TTB_CAMERA_TWIN) and a real run; not recording.")

    print(f"Red: {players[game.RED].name}   Blue: {players[game.BLUE].name}")
    turn_no = 0
    while game.winner(tracked) is None and not game.is_full(tracked):
        turn_no += 1
        jpeg, seen, dets = world.look()
        if seen != tracked:
            if game.is_consistent(seen) and all(t == game.EMPTY or t == v for t, v in zip(tracked, seen)):
                print("Camera sees a move I didn't make; using what I see.")
                tracked = seen
            else:
                print(f"Camera read {''.join(seen)} but I expect {''.join(tracked)}; trusting my record.")
        me = game.whose_turn(tracked)
        brain = players[me]
        move = brain.choose(tracked, me, jpeg or None)
        colour = "Red" if me == game.RED else "Blue"
        caption = f"Turn {turn_no}: {colour} ({brain.name}) plays {game.label(move)}: {brain.note}"
        print(caption)
        if recorder:
            recorder.caption = f"Turn {turn_no}: {colour} ({brain.name}) plays {game.label(move)}"

        if jpeg and not args.dry_run:
            if world.h is not None:
                vision.annotate(jpeg, world.h, s.board, dets, tracked, caption, highlight=move) \
                    .save(run_dir / f"turn_{turn_no:02d}_plan.png")
            else:
                (run_dir / f"turn_{turn_no:02d}_plan.jpg").write_bytes(jpeg)

        world.place(me, move, used[me])
        used[me] += 1
        tracked[move] = me

        # Look again: did the piece actually land there?
        jpeg2, seen2, dets2 = world.look()
        landed = seen2[move] == me
        if not landed and not args.point_only and not args.no_vision:
            print(f"The {colour.lower()} piece isn't on {game.label(move)} yet; one retry.")
            world.place(me, move, used[me])
            used[me] += 1
            jpeg2, seen2, dets2 = world.look()
            landed = seen2[move] == me
        if jpeg2 and not args.dry_run:
            if world.h is not None:
                vision.annotate(jpeg2, world.h, s.board, dets2, seen2,
                                f"Turn {turn_no}: checked {game.label(move)} -> {'OK' if landed else 'MISSED'}") \
                    .save(run_dir / f"turn_{turn_no:02d}_check.png")
            else:
                (run_dir / f"turn_{turn_no:02d}_check.jpg").write_bytes(jpeg2)
        log.write(json.dumps({"turn": turn_no, "player": me, "brain": brain.name, "move": game.label(move),
                              "note": brain.note, "landed": landed, "seen_after": "".join(seen2)}) + "\n")
        print(game.render(tracked), "\n")

    w = game.winner(tracked)
    result = "Draw" if w is None else f"{'Red' if w == game.RED else 'Blue'} ({players[w].name}) wins"
    print(result)
    for b in players.values():
        if isinstance(b, brains.VLMBrain):
            print(f"{b.name} gave {b.mistakes} unusable answers.")
    log.write(json.dumps({"result": result}) + "\n")
    log.close()
    if recorder:
        recorder.caption = result
    if w is not None and hasattr(world, "celebrate"):
        world.celebrate()
    if recorder:
        time.sleep(2)
        n = recorder.stop()
        print(f"Recorded {n} camera frames. Make the video with:\n"
              f"  python scripts/make_video.py {run_dir}")
    print(f"Turn pictures and log: {run_dir}")


if __name__ == "__main__":
    main()
