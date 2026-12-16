"""Hand the robot to its remote and app."""

from __future__ import annotations

from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode
from solarian.core.skill import Skill
from solarian_agibot.action import AgibotAction


class HandOverSkill(Skill):
    """Send :attr:`AgibotAction.HAND_OVER` to ``params["base"]`` and finish.

    For a person who has the robot's app or remote but not the controller:
    the robot stops gesturing and walking under Solarian and waits in stable
    stand, where the app can walk it. It comes back to Solarian as from any
    takeover (see the robot plugin's base module).
    """

    execution_mode = ExecutionMode.INLINE

    description = (
        "Hand the robot's body to its remote control and the Agibot app: stop moving it and leave it "
        "standing, so a person can walk it with the app. Use when store staff ask for it. It comes back "
        "by itself once the robot has stood still for a while."
    )
    examples = (
        {"params": {}, "when": "staff say they want to move the robot with the app, or ask for app mode"},
    )

    def control_step(self, dt):
        self.finish()
        return Action(
            action_type=ActionType.MODULE_ACTION,
            data={self.params["base"]: {"action_type": AgibotAction.HAND_OVER, "data": {}, "params": {}}},
        )
