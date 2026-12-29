"""Top-down inverse kinematics for a 5-DoF arm like the SO-101.

The same approach as Cyberwave's zero-shot picking tutorial: base pan towards
the target, a planar two-link solve for shoulder and elbow, and the wrist
pitched so the gripper points straight down. That is all tic-tac-toe needs.

Model angle conventions (degrees), before the per-joint sign/offset in
config.JointCal turns them into the twin's own joint values:

* pan:   0 = pointing along +x, positive = turning towards +y (left).
* lift:  angle of the upper arm above horizontal (90 = straight up).
* elbow: angle of the forearm relative to the upper arm (0 = straight,
         negative = folded down).
* wrist: angle of the tool relative to the forearm; chosen so the tool
         points straight down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

from .config import ArmGeometry


class Unreachable(ValueError):
    pass


@dataclass
class ModelPose:
    pan: float
    lift: float
    elbow: float
    wrist: float

    def as_dict(self) -> Dict[str, float]:
        return {"pan": self.pan, "lift": self.lift, "elbow": self.elbow, "wrist": self.wrist}


def solve_topdown(x: float, y: float, z: float, g: ArmGeometry) -> ModelPose:
    """Joint angles that put the fingertips at (x, y, z) with the tool vertical."""
    pan = math.degrees(math.atan2(y, x))
    r = math.hypot(x, y)
    # Wrist axis sits `tool` above the fingertip when the tool points down.
    wr = r
    wz = z + g.tool - g.base_height
    d = math.hypot(wr, wz)
    a, b = g.upper_arm, g.forearm
    if d > a + b - 1e-4 or d < abs(a - b) + 1e-4:
        raise Unreachable(f"({x:.3f}, {y:.3f}, {z:.3f}) is out of reach (d={d:.3f} m)")

    # Elbow-up solution.
    cos_elbow = (d * d - a * a - b * b) / (2 * a * b)
    elbow = -math.degrees(math.acos(max(-1.0, min(1.0, cos_elbow))))
    lift = math.degrees(math.atan2(wz, wr)) + math.degrees(
        math.acos(max(-1.0, min(1.0, (a * a + d * d - b * b) / (2 * a * d))))
    )
    # Tool direction = lift + elbow + wrist must equal -90 (straight down).
    wrist = -90.0 - lift - elbow
    return ModelPose(pan=pan, lift=lift, elbow=elbow, wrist=wrist)


def forward_topdown(p: ModelPose, g: ArmGeometry) -> Tuple[float, float, float]:
    """Fingertip position for a model pose. Used by the self-test."""
    l1 = math.radians(p.lift)
    l2 = math.radians(p.lift + p.elbow)
    l3 = math.radians(p.lift + p.elbow + p.wrist)
    r = g.upper_arm * math.cos(l1) + g.forearm * math.cos(l2) + g.tool * math.cos(l3)
    z = g.base_height + g.upper_arm * math.sin(l1) + g.forearm * math.sin(l2) + g.tool * math.sin(l3)
    pan = math.radians(p.pan)
    return r * math.cos(pan), r * math.sin(pan), z
