"""Settings for Tic-Tac-Bot.

Everything that depends on how you built your scene lives here, so the rest of
the code never hard-codes a number. Values come from, in order of priority:

1. environment variables (or a ``.env`` file in the project root),
2. ``calibration.json`` written by ``scripts/calibrate.py`` and ``scripts/jog.py``,
3. the defaults below.

All distances are metres in the arm's base frame: +x points forward from the
arm, +y to the arm's left, +z up, with the origin on the table under the base.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_FILE = ROOT / "calibration.json"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Tiny .env reader so we don't need python-dotenv. Existing env vars win."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if value and key not in os.environ:
            os.environ[key] = value


# SO-101 joint names as LeRobot names them. Cyberwave's twin may use other
# names (its tutorials map keys "1".."6"), so robot.py discovers the real names
# at runtime and you can override the mapping in calibration.json.
DEFAULT_JOINT_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


@dataclass
class ArmGeometry:
    """Approximate SO-101 link lengths. UNVERIFIED: tune with scripts/jog.py.

    The numbers below are rough values for the SO-101's
    shoulder->elbow, elbow->wrist and wrist->fingertip links. The planar IK in
    kinematics.py only needs them to be close; calibrate.py's reach test tells
    you if a cell centre is being missed and by how much.
    """

    base_height: float = 0.115  # table to shoulder-lift axis
    upper_arm: float = 0.116    # shoulder-lift axis to elbow axis
    forearm: float = 0.135      # elbow axis to wrist-flex axis
    tool: float = 0.105         # wrist-flex axis to between the fingertips


@dataclass
class JointCal:
    """Maps a model angle (degrees, see kinematics.py) to the twin's joint.

    twin_degrees = sign * model_degrees + offset, then clamped to [lo, hi].
    """

    name: str
    sign: float = 1.0
    offset: float = 0.0
    lo: float = -180.0
    hi: float = 180.0


@dataclass
class Board:
    """Where the 3x3 board sits on the table (arm base frame)."""

    center: Tuple[float, float] = (0.17, 0.0)
    cell: float = 0.04             # centre-to-centre spacing of cells
    piece_height: float = 0.02     # cube edge length
    hover: float = 0.06            # height above a target before descending

    # Supply trays: where unplayed pieces wait before the arm picks them.
    red_tray: List[Tuple[float, float]] = field(
        default_factory=lambda: [(0.09 + 0.025 * i, 0.14) for i in range(5)]
    )
    blue_tray: List[Tuple[float, float]] = field(
        default_factory=lambda: [(0.09 + 0.025 * i, -0.14) for i in range(5)]
    )

    def cell_xy(self, index: int) -> Tuple[float, float]:
        """Cell 0 is top-left as the camera sees it (row A, col 1)."""
        row, col = divmod(index, 3)
        cx, cy = self.center
        # Row A is farthest from the arm, column 1 is on the arm's left.
        return (cx + (1 - row) * self.cell, cy + (1 - col) * self.cell)


@dataclass
class Settings:
    environment_id: Optional[str] = None
    arm_twin: Optional[str] = None
    camera_twin: Optional[str] = None
    arm_asset: str = "the-robot-studio/so101"
    vlm_model: str = "gemini-robotics-er"
    sim_mode: str = "simulation"
    sim_minutes: float = 30.0

    gripper_open_deg: float = 30.0
    gripper_closed_deg: float = 2.0
    move_steps: int = 12            # interpolation steps per move
    step_delay_s: float = 0.06
    settle_s: float = 0.6

    geometry: ArmGeometry = field(default_factory=ArmGeometry)
    board: Board = field(default_factory=Board)
    joints: Dict[str, JointCal] = field(
        default_factory=lambda: {
            "pan": JointCal("shoulder_pan", lo=-110, hi=110),
            "lift": JointCal("shoulder_lift", lo=-100, hi=100),
            "elbow": JointCal("elbow_flex", lo=-100, hi=100),
            "wrist": JointCal("wrist_flex", lo=-100, hi=100),
            "roll": JointCal("wrist_roll", lo=-160, hi=160),
            "gripper": JointCal("gripper", lo=-10, hi=100),
        }
    )
    # 3x3 pixel->table homography, written by scripts/calibrate.py
    homography: Optional[List[List[float]]] = None

    # ------------------------------------------------------------------
    def save_calibration(self) -> None:
        data = {
            "joints": {k: asdict(v) for k, v in self.joints.items()},
            "geometry": asdict(self.geometry),
            "board": asdict(self.board),
            "homography": self.homography,
            "gripper_open_deg": self.gripper_open_deg,
            "gripper_closed_deg": self.gripper_closed_deg,
        }
        CALIBRATION_FILE.write_text(json.dumps(data, indent=2))
        print(f"Saved {CALIBRATION_FILE}")


def load_settings() -> Settings:
    load_dotenv()
    s = Settings()
    if CALIBRATION_FILE.exists():
        data = json.loads(CALIBRATION_FILE.read_text())
        for key, cal in data.get("joints", {}).items():
            s.joints[key] = JointCal(**cal)
        if "geometry" in data:
            s.geometry = ArmGeometry(**data["geometry"])
        if "board" in data:
            b = data["board"]
            b["center"] = tuple(b["center"])
            b["red_tray"] = [tuple(p) for p in b["red_tray"]]
            b["blue_tray"] = [tuple(p) for p in b["blue_tray"]]
            s.board = Board(**b)
        s.homography = data.get("homography")
        s.gripper_open_deg = data.get("gripper_open_deg", s.gripper_open_deg)
        s.gripper_closed_deg = data.get("gripper_closed_deg", s.gripper_closed_deg)

    env = os.environ.get
    s.environment_id = env("CYBERWAVE_ENVIRONMENT_ID") or s.environment_id
    s.arm_twin = env("TTB_ARM_TWIN") or s.arm_twin
    s.camera_twin = env("TTB_CAMERA_TWIN") or s.camera_twin
    s.vlm_model = env("TTB_VLM_MODEL") or s.vlm_model
    s.sim_mode = env("TTB_SIM_MODE") or s.sim_mode
    if env("TTB_SIM_MINUTES"):
        s.sim_minutes = float(env("TTB_SIM_MINUTES"))
    return s
