"""Walk the base with held keys."""

from __future__ import annotations

from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode
from solarian.core.skill import Skill
from solarian_agibot.action import AgibotAction


class DriveSkill(Skill):
    """Stream the twist the held keys ask for to ``params["base"]``.

    Runs until stopped, so it can stay up while the operator's hands are off
    the keys: with none held it streams nothing and the base stops on its own
    command timeout. Reads the controller's ``keyboard`` module
    (``params["keyboard"]``, ``"keyboard"`` by default).
    """

    execution_mode = ExecutionMode.INLINE
    config_name = "drive"
    config_filename = "drive.yaml"
    ends_by_itself = False

    #: Key -> unit twist ``(vx, vy, wz)`` it adds while held.
    KEYS = {
        "w": (1.0, 0.0, 0.0),
        "s": (-1.0, 0.0, 0.0),
        "a": (0.0, 1.0, 0.0),
        "d": (0.0, -1.0, 0.0),
        "q": (0.0, 0.0, 1.0),
        "e": (0.0, 0.0, -1.0),
    }
    KEY_HELP = [
        ("w / s", "walk forward / back"),
        ("a / d", "step left / right"),
        ("q / e", "turn left / right"),
    ]

    def setup(self):
        cfg = self.load_config()
        self.frequency = float(cfg["frequency"])
        self._speeds = (float(cfg["forward_speed"]), float(cfg["lateral_speed"]), float(cfg["turn_speed"]))
        self.params.setdefault("keyboard", "keyboard")
        self._was_driving = False

    def control_step(self, dt):
        buffer = self.observations.get(self.params["keyboard"])
        keyboard = None if buffer is None else buffer.latest()
        held = keyboard.get("held_keys", ()) if keyboard is not None else ()
        twist = [0.0, 0.0, 0.0]
        for key in held:
            for i, unit in enumerate(self.KEYS.get(key, (0.0, 0.0, 0.0))):
                twist[i] += unit * self._speeds[i]
        driving = any(twist)
        # One zero twist when the keys come up, so the base slows at once
        # rather than at its command timeout.
        if not driving and not self._was_driving:
            return None
        self._was_driving = driving
        return Action(
            action_type=ActionType.MODULE_ACTION,
            data={self.params["base"]: {
                "action_type": AgibotAction.SET_VELOCITY,
                "data": {},
                "params": {"vx": twist[0], "vy": twist[1], "wz": twist[2]},
            }},
        )
