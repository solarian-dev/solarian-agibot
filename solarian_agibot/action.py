"""Action types Agibot humanoid modules handle beyond the core ones.

Walking is the core :attr:`~solarian.core.action.ActionType.SET_VELOCITY`.
"""

from solarian.core.action import ActionType


class AgibotAction(ActionType):
    #: Clear of ``CUSTOM_START`` (a project's own 100, 101, ...), so a robot
    #: carrying another plugin's types resolves either name.
    #:
    #: Command the robot again after a person took it over with its remote
    #: or app (:attr:`~solarian_agibot.event.AgibotEvent.OPERATOR_TOOK_OVER`).
    #: Sent to the base module; no ``params``.
    RESUME_CONTROL = 161
    #: Hand the robot to its app (app mode): stop moving it and leave it in
    #: stable stand, as when a person takes it over
    #: (:attr:`~solarian_agibot.event.AgibotEvent.OPERATOR_TOOK_OVER` with
    #: ``by="hand_over"``). It comes back as from a takeover. Sent to the base
    #: module; no ``params``.
    HAND_OVER = 162
