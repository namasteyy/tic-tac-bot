"""Talking to Cyberwave: session, the SO-101 arm and the overhead camera.

Every SDK call here is one that exists in cyberwave 0.7.6 (read from the
package source on 17 Dec 2026):

* ``Cyberwave()``                      reads CYBERWAVE_API_KEY from the env
* ``cw.affect("simulation")``          starts/reuses a MuJoCo run (billable, ~0.6 credits/h)
* ``cw.affect("playground")``          free browser sim; NO camera frames there
* ``cw.twin(asset_key, environment_id=...)`` / ``cw.twin(twin_id=...)``
* ``twin.joints.list()``               controllable joint names
* ``twin.set_joints({...}, degrees=True)``
* ``twin.get_joints()``                live view of joint positions (radians)
* ``twin.get_frame("bytes")``          JPEG from the camera (MuJoCo only)
* ``cw.environments.simulations.get_active(env)`` / ``sim.stop()``
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from .config import Settings, DEFAULT_JOINT_ORDER
from .kinematics import ModelPose, solve_topdown


def connect(settings: Settings, mode: Optional[str] = None):
    """Create the client and pick the runtime. Returns the client."""
    from cyberwave import Cyberwave  # imported lazily so the self-test runs offline

    cw = Cyberwave(environment_id=settings.environment_id) if settings.environment_id else Cyberwave()
    mode = mode or settings.sim_mode
    if mode in ("simulation", "sim", "mujoco"):
        print(f"Starting or reusing a MuJoCo run for up to {settings.sim_minutes:.0f} min "
              "(billed per minute; stop it with scripts/stop_sim.py).")
        cw.affect("simulation", duration=settings.sim_minutes * 60)
    else:
        cw.affect(mode)
    return cw


def stop_simulation(cw: Any, environment_id: str) -> bool:
    sim = cw.environments.simulations.get_active(environment_id)
    if sim is None:
        return False
    sim.stop()
    return True


class Camera:
    def __init__(self, cw: Any, twin_ref: str):
        self.twin = cw.twin(twin_id=twin_ref)

    def jpeg(self, wait_s: float = 20.0) -> bytes:
        # get_frame exists on camera-capable twins; capture_frame is the older path.
        # A fresh MuJoCo run takes a few seconds before its first frame, so retry.
        deadline = time.time() + wait_s
        data, last_err = None, None
        while True:
            try:
                if hasattr(self.twin, "get_frame"):
                    data = self.twin.get_frame("bytes")
                else:
                    data = self.twin.capture_frame("bytes")
            except Exception as e:
                last_err = e
            if data or time.time() > deadline:
                break
            time.sleep(2)
        if not data and last_err is not None:
            raise last_err
        if not data:
            raise RuntimeError(
                "No camera frame. Frames only exist while a MuJoCo run is "
                "'running' (TTB_SIM_MODE=simulation), and the camera twin must "
                "be MuJoCo-compatible."
            )
        return data


class Arm:
    """SO-101 wrapper that speaks in table coordinates."""

    def __init__(self, cw: Any, settings: Settings):
        self.s = settings
        if settings.arm_twin:
            self.twin = cw.twin(twin_id=settings.arm_twin)
        else:
            self.twin = cw.twin(settings.arm_asset, environment_id=settings.environment_id)
        self.names = self._resolve_joint_names()
        self.last: Dict[str, float] = {k: 0.0 for k in self.names}

    # -- setup ---------------------------------------------------------
    def _resolve_joint_names(self) -> Dict[str, str]:
        """Map our keys (pan, lift, ...) to the twin's real joint names.

        Order of trust: calibration.json names that exist on the twin, then
        position in the list for twins that name joints "1".."6".
        """
        real: List[str] = list(self.twin.joints.list())
        keys = ["pan", "lift", "elbow", "wrist", "roll", "gripper"]
        mapping: Dict[str, str] = {}
        for key in keys:
            want = self.s.joints[key].name
            if want in real:
                mapping[key] = want
        if len(mapping) < len(keys) and len(real) >= len(keys):
            print(f"Joint names on this twin: {real}. Mapping by order; "
                  "fix names in calibration.json if this is wrong.")
            for key, name in zip(keys, real):
                mapping.setdefault(key, name)
        missing = [k for k in keys if k not in mapping]
        if missing:
            raise RuntimeError(f"Could not find joints for {missing}. Twin has {real}.")
        return mapping

    # -- low level -----------------------------------------------------
    def _to_twin(self, key: str, model_deg: float) -> float:
        cal = self.s.joints[key]
        v = cal.sign * model_deg + cal.offset
        return max(cal.lo, min(cal.hi, v))

    def command(self, target: Dict[str, float]) -> None:
        """Ramp from the last command to `target` (twin degrees, by our keys)."""
        start = dict(self.last)
        steps = max(1, self.s.move_steps)
        for i in range(1, steps + 1):
            t = i / steps
            t = t * t * (3 - 2 * t)  # smoothstep: gentle start and stop, looks better on video
            frame = {self.names[k]: start.get(k, v) + (v - start.get(k, v)) * t
                     for k, v in target.items()}
            self.twin.set_joints(frame, degrees=True)
            time.sleep(self.s.step_delay_s)
        self.last.update(target)
        time.sleep(self.s.settle_s)

    def read_degrees(self) -> Dict[str, float]:
        view = self.twin.get_joints()
        return {k: math.degrees(float(view[n])) for k, n in self.names.items() if n in view}

    def verify(self, tol_deg: float = 6.0) -> List[str]:
        """Commands can succeed without motion, so compare telemetry to intent."""
        try:
            actual = self.read_degrees()
        except Exception as exc:  # telemetry is best-effort
            print(f"(joint read-back unavailable: {exc})")
            return []
        return [k for k, v in self.last.items()
                if k in actual and abs(actual[k] - v) > tol_deg]

    # -- gripper -------------------------------------------------------
    def gripper(self, open_: bool) -> None:
        deg = self.s.gripper_open_deg if open_ else self.s.gripper_closed_deg
        self.command({"gripper": self._to_twin("gripper", deg)})

    # -- cartesian -----------------------------------------------------
    def go(self, x: float, y: float, z: float) -> None:
        pose: ModelPose = solve_topdown(x, y, z, self.s.geometry)
        target = {k: self._to_twin(k, v) for k, v in pose.as_dict().items()}
        self.command(target)

    def home(self) -> None:
        self.command({k: self._to_twin(k, v) for k, v in
                      {"pan": 0, "lift": 80, "elbow": -100, "wrist": -70, "roll": 0}.items()})

    def pick_and_place(self, src: Tuple[float, float], dst: Tuple[float, float]) -> None:
        b = self.s.board
        grab_z = b.piece_height * 0.5
        self.gripper(open_=True)
        self.go(src[0], src[1], grab_z + b.hover)
        self.go(src[0], src[1], grab_z)
        self.gripper(open_=False)
        self.go(src[0], src[1], grab_z + b.hover)
        self.go(dst[0], dst[1], grab_z + b.hover)
        self.go(dst[0], dst[1], grab_z + 0.004)
        self.gripper(open_=True)
        self.go(dst[0], dst[1], grab_z + b.hover)

    def point_at(self, dst: Tuple[float, float]) -> None:
        """Fallback when grasping is unreliable: hover over the chosen cell."""
        self.go(dst[0], dst[1], self.s.board.hover)
