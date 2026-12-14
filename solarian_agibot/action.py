"""Action types Agibot humanoid modules handle beyond the core ones."""

from solarian.core.action import ActionType


class AgibotAction(ActionType):
    #: Walk at a body twist until the next command, or stop once
    #: ``command_timeout_s`` passes without one. The twist travels in
    #: ``params``: ``vx`` and ``vy`` in m/s (x forward, y left), ``wz`` in
    #: rad/s (counter-clockwise from above). A missing key is 0.
    #:
    #: Clear of ``CUSTOM_START`` (a project's own 100, 101, ...) and of
    #: LeKiwi's 150, so a robot carrying both plugins resolves either name.
    SET_VELOCITY = 160
    #: Command the robot again after a person took it over with its remote
    #: or app (:attr:`~solarian_agibot.event.AgibotEvent.OPERATOR_TOOK_OVER`).
    #: Sent to the base module; no ``params``.
    RESUME_CONTROL = 161
