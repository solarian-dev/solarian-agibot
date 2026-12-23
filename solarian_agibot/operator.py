"""Who has the robot: Solarian, or a person with the robot's remote or app.

A robot's bridge decides when a person took the robot over, which differs
per robot, and keeps the state in an :class:`OperatorWatch`. Its base module
reports the changes as events through :class:`OperatorEvents`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from solarian.core.action import ModuleAction, action_handler
from solarian_agibot.action import AgibotAction
from solarian_agibot.event import AgibotEvent

logger = logging.getLogger(__name__)

#: The ``operator`` after ``AgibotAction.STOP_MOTION``: nobody moves the robot.
STOPPED = "stopped"

#: Why a stop was not seen to end standing still (``StopOutcome.reason``):
#: a full-body motion plays, which this robot is not set to cut;
STOP_FULL_BODY = "full_body_motion"
#: the robot is not on its feet, where asking it to stand could throw it;
STOP_NOT_UPRIGHT = "not_upright"
#: the robot refused to stop;
STOP_REFUSED = "refused"
#: its reports did not show it standing still in time.
STOP_UNCONFIRMED = "unconfirmed"


@dataclass(frozen=True)
class StopOutcome:
    """How a stop ended: ``standing`` only if the robot was seen standing still."""

    standing: bool
    reason: str = ""


class OperatorWatch:
    """Whether a person took the robot from Solarian, and who.

    ``home`` is what a person does to give it back, as the warning tells
    them (the mode a person puts the robot in, such as ``stable stand``).

    Not thread-safe: the bridge calls it under its own lock, and when
    :meth:`take_back` returns True clears its targets, so each group starts
    again from where it stands.
    """

    def __init__(self, robot: str, home: str):
        self.robot = robot
        self.home = home
        #: Who took the robot (the robot's name for the input source, or
        #: ``mode`` for a mode change), or None while Solarian has it.
        self.operator: str | None = None

    def yield_to(self, operator: str, why: str, back: str | None = None) -> bool:
        """Stop commanding the robot; False if a person already has it.

        ``back`` is what a person does to hand it back, as the warning says;
        by default they put it in ``home``.
        """
        if self.operator is not None:
            return False
        logger.warning(
            "%s: %s; Solarian stops moving the robot until %s, "
            "or AgibotAction.RESUME_CONTROL is sent to the base module.",
            self.robot, why, back or f"a person puts it in {self.home}",
        )
        self.operator = operator
        return True

    def stop(self) -> None:
        """Command nothing, whoever had the robot, until it is resumed or handed over."""
        logger.warning(
            "%s: told to stop; it stays still until AgibotAction.RESUME_CONTROL or HAND_OVER is sent to the base module.",
            self.robot,
        )
        self.operator = STOPPED

    def take_back(self, why: str) -> bool:
        """Command the robot again; False if Solarian already has it."""
        if self.operator is None:
            return False
        logger.info("%s: %s; Solarian has the robot again", self.robot, why)
        self.operator = None
        return True


class OperatorEvents:
    """Mixin for a robot's base module, first in its bases::

        class A3BaseModule(OperatorEvents, AgibotBaseModule):
            bridge_bus_class = A3Bus

    It emits :attr:`AgibotEvent.OPERATOR_TOOK_OVER` when the bridge's
    ``operator`` is set and :attr:`AgibotEvent.CONTROL_RESUMED` when it
    clears, once per change, and passes :attr:`AgibotAction.RESUME_CONTROL`
    to the bridge's ``resume()`` and :attr:`AgibotAction.STOP_MOTION` to its
    ``stop_motion(full_body)``, whose ``stop_outcome`` (None until it is
    known) becomes :attr:`AgibotEvent.MOTION_STOPPED`. The bridge is the
    ``bridge`` of the module's connected bus of ``bridge_bus_class``; in sim
    there is none, nobody takes over, and a stop holds the base here.
    """

    #: The robot's bus class, whose instances carry the bridge.
    bridge_bus_class: type

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: The bridge's ``operator`` as last reported in an event.
        self.reported_operator: str | None = None
        #: ``stopped`` in sim, where no bridge keeps it.
        self._sim_operator: str | None = None
        #: Whether a stop's outcome is still to be reported.
        self._stop_asked = False

    def bridge(self) -> Any | None:
        """The robot's bridge, or None in sim, where the axes are on another bus."""
        for bus in self.module_bus.component_bus_by_port.values():
            if isinstance(bus, self.bridge_bus_class) and bus.is_connected:
                return bus.bridge
        return None

    @action_handler(AgibotAction.RESUME_CONTROL)
    def _handle_resume_control(self, action: ModuleAction, t_now: float) -> bool:
        self._sim_operator = None
        if (bridge := self.bridge()) is not None:
            bridge.resume()
        return True

    @action_handler(AgibotAction.STOP_MOTION)
    def _handle_stop_motion(self, action: ModuleAction, t_now: float) -> bool:
        self._halt()
        self._stop_asked = True
        if (bridge := self.bridge()) is not None:
            bridge.stop_motion(full_body=self.cfg.stop_full_body_motion)
        elif any(isinstance(bus, self.bridge_bus_class) for bus in self.module_bus.component_bus_by_port.values()):
            self._stop_asked = False
            self.emit(AgibotEvent.MOTION_STOPPED, standing=False, reason=STOP_UNCONFIRMED)
        else:
            self._sim_operator = STOPPED
        return True

    def control_step(self):
        bridge = self.bridge()
        if bridge is None and self._sim_operator == STOPPED:
            self._halt()
        super().control_step()
        operator = self._sim_operator if bridge is None else bridge.operator
        if operator != self.reported_operator:
            self.reported_operator = operator
            if operator is None:
                self.emit(AgibotEvent.CONTROL_RESUMED)
            else:
                self.emit(AgibotEvent.OPERATOR_TOOK_OVER, by=operator)
        if not self._stop_asked:
            return
        if operator != STOPPED:
            # Resumed or handed over before it was known.
            self._stop_asked = False
            return
        if bridge is not None:
            outcome = bridge.stop_outcome
        else:
            outcome = None if np.any(self.twist) else StopOutcome(standing=True)
        if outcome is not None:
            self._stop_asked = False
            self.emit(AgibotEvent.MOTION_STOPPED, standing=outcome.standing, reason=outcome.reason)
