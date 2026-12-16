"""Walk a bounded distance and turn, then stop."""

from __future__ import annotations

import math
import time
from typing import Any, Mapping

import numpy as np

from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode
from solarian.core.skill import Skill
from solarian_agibot.action import AgibotAction


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def time_limit(cfg: Mapping[str, Any], distance_m: float, turn_deg: float) -> float:
    """Twice the time at cruise speed, plus slack for accelerating."""
    walk_s = abs(distance_m) / float(cfg["speed"])
    turn_s = math.radians(abs(turn_deg)) / float(cfg["turn_speed"])
    return 2.0 * (walk_s + turn_s) + 4.0


class WalkSkill(Skill):
    """Walk ``forward_m`` / ``lateral_m`` and turn ``turn_deg`` from where the base stands.

    The goal is relative to the base's pose when the skill starts, in that
    pose's frame (x forward, y left, counter-clockwise turns positive). The
    skill streams a body twist toward it from the base's odometry (``x``, ``y``,
    ``yaw`` on ``params["base"]``) and finishes once it is within tolerance;
    the base stops by itself when the stream ends. Distance and turn are capped
    by ``walk.yaml`` (bundled, overridden by ``conf/skills/walk.yaml``), so a
    planner's mistake stays small.
    """

    execution_mode = ExecutionMode.INLINE
    config_name = "walk"
    config_filename = "walk.yaml"

    description = (
        "Walk a short distance and/or turn in place, relative to where the robot stands now, "
        "then stop. forward_m is forward (negative is back), lateral_m is to the robot's "
        "left; positive turn_deg turns left. Ends when it gets there."
    )
    examples = (
        {"params": {"forward_m": 0.5}, "when": "take a few steps forward"},
        {"params": {"turn_deg": 90}, "when": "turn to face the robot's left"},
        {"params": {"forward_m": -0.3}, "when": "step back from the person"},
    )

    @classmethod
    def tool_spec(cls, params: Mapping[str, Any]) -> dict[str, Any]:
        cfg = cls.load_config()
        spec = super().tool_spec(params)
        dist, turn = float(cfg["max_distance_m"]), float(cfg["max_turn_deg"])
        spec["parameters"] = {
            "type": "object",
            "properties": {
                "forward_m": {"type": "number", "minimum": -dist, "maximum": dist},
                "lateral_m": {"type": "number", "minimum": -dist, "maximum": dist},
                "turn_deg": {"type": "number", "minimum": -turn, "maximum": turn},
            },
        }
        spec["max_duration_s"] = time_limit(cfg, math.hypot(dist, dist), turn)
        return spec

    def setup(self):
        self._cfg = {key: float(value) for key, value in self.load_config().items()}
        self.frequency = self._cfg["frequency"]
        dist, turn = self._cfg["max_distance_m"], self._cfg["max_turn_deg"]
        self._forward = float(np.clip(float(self.params.get("forward_m") or 0.0), -dist, dist))
        self._lateral = float(np.clip(float(self.params.get("lateral_m") or 0.0), -dist, dist))
        turn_deg = float(np.clip(float(self.params.get("turn_deg") or 0.0), -turn, turn))
        self._turn = math.radians(turn_deg)
        self._goal: np.ndarray | None = None
        self._give_up_at = time.monotonic() + time_limit(
            self._cfg, math.hypot(self._forward, self._lateral), turn_deg
        )

    def _pose(self) -> np.ndarray | None:
        buffer = self.observations.get(self.params["base"])
        obs = None if buffer is None else buffer.latest()
        if obs is None:
            return None
        try:
            return np.array([float(obs[axis].value) for axis in ("x", "y", "yaw")])
        except (KeyError, AttributeError, TypeError, ValueError):
            return None

    def _twist(self, vx: float, vy: float, wz: float) -> Action:
        return Action(
            action_type=ActionType.MODULE_ACTION,
            data={self.params["base"]: {
                "action_type": AgibotAction.SET_VELOCITY,
                "data": {},
                "params": {"vx": vx, "vy": vy, "wz": wz},
            }},
        )

    def control_step(self, dt):
        pose = self._pose()
        if pose is None:
            if time.monotonic() >= self._give_up_at:
                self.fail(f"no pose from {self.params['base']} to walk from")
            return None
        c, s = math.cos(pose[2]), math.sin(pose[2])
        if self._goal is None:
            self._goal = np.array([
                pose[0] + c * self._forward - s * self._lateral,
                pose[1] + s * self._forward + c * self._lateral,
                wrap_angle(pose[2] + self._turn),
            ])

        dx, dy = self._goal[:2] - pose[:2]
        ex, ey = c * dx + s * dy, -s * dx + c * dy
        eyaw = wrap_angle(self._goal[2] - pose[2])
        cfg = self._cfg
        if (math.hypot(ex, ey) <= cfg["position_tolerance_m"]
                and abs(eyaw) <= math.radians(cfg["angle_tolerance_deg"])):
            self.finish()
            return self._twist(0.0, 0.0, 0.0)
        if time.monotonic() >= self._give_up_at:
            self.fail(
                f"did not get there in time: {math.hypot(ex, ey):.2f} m and "
                f"{math.degrees(eyaw):.0f} deg left"
            )

        linear = cfg["kp_linear"] * np.array([ex, ey])
        norm = float(np.linalg.norm(linear))
        if norm > cfg["speed"]:
            linear *= cfg["speed"] / norm
        wz = float(np.clip(cfg["kp_angular"] * eyaw, -cfg["turn_speed"], cfg["turn_speed"]))
        # The robot does not step for less than the minimum speeds, so an axis
        # still off target gets at least them. Within tolerance / sqrt(2) on
        # both axes the position is within tolerance, so the walk can finish.
        settled = cfg["position_tolerance_m"] / math.sqrt(2.0)
        for i, error in enumerate((ex, ey)):
            linear[i] = 0.0 if abs(error) <= settled else math.copysign(max(abs(linear[i]), cfg["min_speed"]), error)
        if abs(eyaw) <= math.radians(cfg["angle_tolerance_deg"]):
            wz = 0.0
        else:
            wz = math.copysign(max(abs(wz), cfg["min_turn_speed"]), eyaw)
        return self._twist(float(linear[0]), float(linear[1]), wz)
