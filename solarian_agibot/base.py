"""
Legged base of an Agibot humanoid, commanded by a body twist.

The robot's own locomotion controller keeps it balanced and places the feet;
what a skill gives it is a velocity. So the module's components are not leg
joints but the base's planar pose in its odometry frame, ``x`` and ``y`` in m
and ``yaw`` in rad, each taking a world-frame speed write and reporting its
position. In simulation they are planar joints on the body's root driven by
velocity actuators, so the humanoid glides instead of stepping; on hardware the
robot's bus turns the same writes back into a body twist for the locomotion
controller and reports odometry.

The concrete robot plugin declares the three components with its own
actuator class (its bus), with ``mode: raw`` so values stay in m and rad.

A locomotion controller keeps walking at the last twist it was given, so the
module stops the base when commands stop arriving (``command_timeout_s``), when
the robot's link watchdog fires (``HOLD_SAFE``), and when it shuts down.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from solarian.core.action import ActionType, ModuleAction, action_handler
from solarian.core.actuator_module import ActuatorModule
from solarian.core.configs import ModuleConfig
from solarian.core.data import PosData, SpeedData
from solarian.core.execution import WorkerExit

logger = logging.getLogger("module")

#: The components a concrete base declares, in twist order.
PLANAR_AXES = ("x", "y", "yaw")


class AgibotBaseConfig(ModuleConfig):
    """Walking limits. Defaults sit well inside what the X2's controller accepts."""

    #: m/s, forward (negative is backward).
    max_forward_speed: float = 0.6
    #: m/s, sideways.
    max_lateral_speed: float = 0.4
    #: rad/s.
    max_angular_speed: float = 1.0
    #: m/s^2 and rad/s^2. A step change in twist would make the balance
    #: controller lurch; a slow ramp lingers where it does not step cleanly.
    max_linear_accel: float = 1.0
    max_angular_accel: float = 3.0
    #: Seconds without a ``SET_VELOCITY`` before the base stops. A teleop or
    #: skill streams the command; one that stalls must not leave it walking.
    command_timeout_s: float = 0.3
    #: Whether ``AgibotAction.STOP_MOTION`` also cuts a full-body motion the
    #: robot plays (a LinkCraft dance). Agibot documents no way to do it that
    #: is sure to end standing, so turn it on only for a robot tested, on a
    #: support frame, to stay on its feet; off, the motion plays to its end.
    stop_full_body_motion: bool = False


def body_to_world(twist: np.ndarray, yaw: float) -> np.ndarray:
    """``(vx, vy, wz)`` in the body frame as world-frame ``(x', y', yaw')``."""
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy, wz = twist
    return np.array([c * vx - s * vy, s * vx + c * vy, wz])


class AgibotBaseModule(ActuatorModule):
    """A humanoid's walking base.

    Command it with :attr:`ActionType.SET_VELOCITY`, the twist in ``params``::

        Action(
            action_type=ActionType.MODULE_ACTION,
            data={"base": {
                "action_type": ActionType.SET_VELOCITY,
                "data": {},
                "params": {"vx": 0.2, "vy": 0.0, "wz": 0.3},
            }},
        )
    """

    kind: str = "mobile_base"
    config_class = AgibotBaseConfig

    # A backlog of twists is stale the same way a backlog of SERVO_J is.
    _DRIVE_ACTION_TYPES = ActuatorModule._DRIVE_ACTION_TYPES | {int(ActionType.SET_VELOCITY)}

    def __init__(self, cfg=None, name=None, observation_buffer=None, action_queue=None):
        super().__init__(cfg, name, observation_buffer, action_queue)
        #: Commanded and currently driven body twist ``(vx, vy, wz)``; the
        #: driven one ramps toward the commanded one under the accel limits.
        self.target_twist = np.zeros(3)
        self.twist = np.zeros(3)
        self.t_last_command = -math.inf
        self._t_last_step: float | None = None

    def initialize(self):
        self._write_planar_speeds(np.zeros(3))

    def reset(self):
        self.target_twist = np.zeros(3)
        self.twist = np.zeros(3)
        self.t_last_command = -math.inf
        self._t_last_step = None

    # ---- commands -----------------------------------------------------------
    @action_handler(ActionType.SET_VELOCITY)
    def _handle_set_velocity(self, action: ModuleAction, t_now: float) -> bool:
        params = action.params
        try:
            vx, vy, wz = (float(params.get(key, 0.0)) for key in ("vx", "vy", "wz"))
        except (TypeError, ValueError):
            logger.warning("Module '%s': malformed SET_VELOCITY %r; stopping.", self.name, params)
            self.target_twist = np.zeros(3)
            return True
        if not all(math.isfinite(v) for v in (vx, vy, wz)):
            logger.warning("Module '%s': non-finite SET_VELOCITY %r; stopping.", self.name, params)
            self.target_twist = np.zeros(3)
            return True
        cfg = self.cfg
        self.target_twist = np.array([
            float(np.clip(vx, -cfg.max_forward_speed, cfg.max_forward_speed)),
            float(np.clip(vy, -cfg.max_lateral_speed, cfg.max_lateral_speed)),
            float(np.clip(wz, -cfg.max_angular_speed, cfg.max_angular_speed)),
        ])
        self.t_last_command = t_now
        return True

    def _halt(self) -> None:
        """Slow to a standstill at the acceleration limits."""
        self.target_twist = np.zeros(3)
        self.t_last_command = -math.inf

    @action_handler(ActionType.HOLD_SAFE)
    def _handle_hold_safe(self, action: ModuleAction, t_now: float) -> bool:
        self._halt()
        return True

    @action_handler(ActionType.CANCEL_TRAJECTORY)
    def _handle_cancel_trajectory(self, action: ModuleAction, t_now: float) -> bool:
        self._halt()
        return True

    @action_handler(ActionType.STOP_J)
    def _handle_stop_j(self, action: ModuleAction, t_now: float) -> bool:
        self._halt()
        return True

    # ---- control loop -------------------------------------------------------
    def control_step(self):
        now = time.monotonic()
        # Capped so a stalled tick cannot license one huge jump in speed.
        dt = 0.0 if self._t_last_step is None else min(now - self._t_last_step, 2.0 / self.frequency)
        self._t_last_step = now

        if now - self.t_last_command > self.cfg.command_timeout_s:
            self.target_twist = np.zeros(3)
        self.twist = self._ramp(self.twist, self.target_twist, dt)
        self._write_planar_speeds(self.twist)

    def _ramp(self, current: np.ndarray, target: np.ndarray, dt: float) -> np.ndarray:
        step = target - current
        linear = float(np.hypot(step[0], step[1]))
        max_linear = self.cfg.max_linear_accel * dt
        if linear > max_linear:
            step[:2] *= max_linear / linear
        max_angular = self.cfg.max_angular_accel * dt
        step[2] = max(-max_angular, min(max_angular, step[2]))
        return current + step

    def _write_planar_speeds(self, twist: np.ndarray) -> None:
        yaw = float(self.read_sensors(PosData, ["yaw"])["yaw"]["value"])
        speeds = body_to_world(twist, yaw)
        self.write_actuators({
            axis: SpeedData(value=float(speed)) for axis, speed in zip(PLANAR_AXES, speeds)
        })

    def worker_teardown(self, exit_reason: WorkerExit) -> None:
        if self.is_connected:
            try:
                self._write_planar_speeds(np.zeros(3))
            except Exception as exc:  # noqa: BLE001 - teardown must reach disconnect
                logger.warning("Module '%s': could not stop the base (%s)", self.name, exc)
        super().worker_teardown(exit_reason)
