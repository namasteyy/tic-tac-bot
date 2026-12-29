# Tic-Tac-Bot

An SO-101 robot arm that plays tic-tac-toe in Cyberwave's simulator. It
**looks** at the board through an overhead camera, **decides** a move,
**picks up** a cube and **places** it, then looks again to check it landed.

**The problem it explores:** most pick-and-place demos are told exactly where
things are. Tic-Tac-Bot has to work it out from a camera picture, the way a
real robot would, and close the loop by checking its own work. Tic-tac-toe
keeps the rules simple so the interesting part is perception and control.

The fun part is who's deciding. You can pit a perfect minimax player against a
vision-language model that only gets the camera picture, or play the robot
yourself.

```
 overhead camera ──► VLM detect_points ──► homography ──► 3x3 board state
                     ("red cubes", "blue cubes")            │
                                                            ▼
           ┌──────── brain: minimax | VLM | human | random ─┘
           ▼
   top-down IK ──► SO-101 pick from tray ──► place on cell ──► look again (retry once)
```

Built for Cohort 3 of the Cyberwave Builders Program (Simulation Track).

## Quick start

You need Python 3.10+ and a Cyberwave account (free credits are enough).

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # Windows: copy .env.example .env
# put your API key in .env (Cyberwave: Profile -> API Tokens) and your
# environment and twin UUIDs (see "Build the scene" below)
python scripts/selftest.py                            # offline, no account needed
python scripts/check_setup.py                         # free Playground check
python scripts/play.py --no-vision --record --red minimax --blue random   # MuJoCo game, no model calls
python scripts/stop_sim.py                            # always, when you're done
python scripts/make_video.py runs/<time>              # demo MP4 from the recorded camera
```

For the full vision loop, calibrate the camera and play against the model:

```bash
python scripts/check_setup.py --frame
python scripts/calibrate.py --auto        # or --pixels "u,v u,v u,v u,v"
python scripts/play.py --red minimax --blue vlm
python scripts/stop_sim.py
```

## What's in here

| Path | What it does |
| --- | --- |
| `tictacbot/game.py` | Rules and a perfect-play minimax opponent |
| `tictacbot/kinematics.py` | Top-down IK: base pan + two-link solve, gripper pointing down |
| `tictacbot/vision.py` | Camera frame → VLM points → table coordinates → board; turn pictures |
| `tictacbot/brains.py` | The players: minimax, VLM, human, random |
| `tictacbot/robot.py` | Cyberwave session, arm and camera wrappers |
| `tictacbot/config.py` | Every scene-dependent number, overridable by `calibration.json` |
| `scripts/selftest.py` | Offline checks, no account needed |
| `scripts/check_setup.py` | Proves your key, environment, arm and camera work |
| `scripts/jog.py` | Learn the joint directions, save corrections, reach test |
| `scripts/calibrate.py` | Maps camera pixels to the table |
| `scripts/play.py` | Plays a game |
| `scripts/replay_video.py` | Animated top-down replay drawn from the game logic and IK (labelled as not simulator footage), no account needed |
| `scripts/make_video.py` | Turns a `--record` run into a demo MP4 under 3 minutes |
| `scripts/stop_sim.py` | Stops the MuJoCo run so it stops using credits |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill it in
python scripts/selftest.py  # offline, should print "All offline checks passed."
python scripts/play.py --dry-run --blue random
```

You need, from your Cyberwave account:

1. **API key:** Profile → API Tokens. Put it in `.env` as `CYBERWAVE_API_KEY`.
2. **An environment:** Dashboard → Blank environment. Put its UUID (not the slug,
   which the API rejects) into `CYBERWAVE_ENVIRONMENT_ID`.

## Build the scene (in the browser editor)

All positions are in the arm's frame: +x forward from the arm, +y to the arm's
left. Defaults live in `tictacbot/config.py` (`Board`).

1. **Arm:** Add from Catalog → The Robot Studio **SO-101**
   (`the-robot-studio/so101`). Put its base at the origin, facing +x.
2. **Board:** a 12 cm square centred 17 cm in front of the arm (3 × 3 cells
   of 4 cm). Put a small marker object at each of its four outer corners so
   `calibrate.py --auto` can find them.
3. **Pieces:** five red and five blue ~2 cm cubes. Red tray: x = 9, 11.5, 14,
   16.5, 19 cm at y = +14 cm. Blue tray: the same x at y = −14 cm.
4. **Camera:** an RGB camera looking straight down at the board, with the far
   edge of the table at the top of the picture. Copy its twin id into
   `TTB_CAMERA_TWIN`.
5. **MuJoCo:** every twin must be marked MuJoCo-compatible, or the cloud run
   won't start.

Not confirmed yet: which simple objects (cubes, markers) the catalog offers
and whether you can colour them. If you can't get red and blue, any two
objects the model can tell apart work; change `RED_PROMPT` and
`BLUE_PROMPT` in `tictacbot/vision.py`.

## Run it

```bash
python scripts/check_setup.py            # free Playground: arm + joint names
python scripts/jog.py raw pan 30         # watch which way each joint moves
python scripts/jog.py set lift --sign -1 # fix a joint that went the wrong way
python scripts/jog.py reach              # hover over every cell and tray slot
python scripts/check_setup.py --frame    # MuJoCo: saves runs/check_frame.jpg
python scripts/calibrate.py --probe "red cubes"
python scripts/calibrate.py --auto       # or --pixels "u,v u,v u,v u,v"
python scripts/play.py --red minimax --blue human
python scripts/play.py --red minimax --blue vlm
python scripts/stop_sim.py               # always, when you're done
```

Each game writes `runs/<time>/turn_NN_plan.png` (what the robot saw and chose)
and `turn_NN_check.png` (did the piece land), plus `log.jsonl`. Those
pictures are your demo-video B-roll.

If model calls are blocked (for example HTTP 402 from Cyberwave's model API),
`--no-vision` plays without the camera model: the robot keeps the board
state itself and still saves a camera frame per turn.

If grasping in MuJoCo is unreliable, `--point-only` makes the arm hover over
its chosen cell instead, so the rest of the demo still works.

## Cost

* **Playground** (browser) is free but has no camera frames. Use it for
  `check_setup.py`, `jog.py` and IK tuning.
* **MuJoCo** costs about 0.6 credits an hour (0.01 a minute) according to the
  SDK. `connect()` caps a run at `TTB_SIM_MINUTES` (30 by default). Run
  `scripts/stop_sim.py` when you finish.
* **Model calls** are billed per call. A turn makes up to five (two to read
  the board, two to check, one if the VLM is playing). The per-call price isn't
  in the docs; check the Usage page in Organization Settings after your first
  game.

## What's verified and what isn't

Verified against the source of `cyberwave` 0.7.6 (17 Dec 2026):
`Cyberwave()`, `cw.affect("playground" | "simulation", duration=...)`,
`cw.twin(...)`, `twin.joints.list()`, `twin.set_joints(..., degrees=True)`,
`twin.get_joints()`, `twin.get_frame("bytes")`,
`cw.models.playground(slug).run(image=..., prompt=..., structured_task=...)`,
`cw.environments.simulations.get_active(env).stop()`. Camera frames only
exist in MuJoCo. Points come back as `[y, x]` on a 0–1000 grid.

Checked on a real account (18 Dec 2026, cyberwave 0.7.8): the offline
self-test, `check_setup.py` in Playground, `jog.py reach` over every cell and
tray slot, and a MuJoCo camera frame. The API wants UUIDs, not slugs, for the
environment. The model calls were blocked on that account by a billing
error (HTTP 402), which is why `--no-vision` exists.

Still not verified:

* The exact joint names on the SO-101 twin (on 18 Dec they listed as `_1`…`_6`). `robot.py` discovers them and
  falls back to list order; `jog.py set --name` fixes a wrong one.
* Joint zero positions and directions: tune with `jog.py`.
* SO-101 link lengths in `ArmGeometry` are approximations.
* The exact JSON shape of `detect_points` output. `parse_points` accepts
  several shapes; `calibrate.py --probe` prints the raw answer so you can check.
* The model slug. Copy it from the model's catalog page into `TTB_VLM_MODEL`.
* Whether model runs return synchronously. If you get status `queued`,
  ask in #builders-faq how to wait for the result.

## Troubleshooting

* **`400 workspace_required`:** set `CYBERWAVE_WORKSPACE_ID`.
* **`SimulationNotRunningError` on a frame:** you're in Playground, or the
  MuJoCo run is still loading. Use `TTB_SIM_MODE=simulation` and wait.
* **Arm doesn't move but no error:** commands can succeed without motion.
  `Arm.verify()` compares telemetry to the target and prints a warning.
* **`Unreachable`:** the board or tray is too far for a gripper pointing
  straight down. Move it closer or shrink `cell`.

## Licence

MIT. Uses the MIT-licensed Cyberwave Python SDK.
