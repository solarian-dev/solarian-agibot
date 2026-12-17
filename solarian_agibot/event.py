from solarian.core.event import EventType


class AgibotEvent(EventType):
    """What an Agibot humanoid's base module emits, with ``data``:

    - ``OPERATOR_TOOK_OVER``: a person took the robot, and Solarian stopped
      moving it. ``by`` is the robot's name for the input source that took
      walking (``rc`` for the remote), ``mode`` when the motion mode changed
      outside Solarian, or ``hand_over`` after
      :attr:`~solarian_agibot.action.AgibotAction.HAND_OVER` (app mode). It
      stays stopped until
      :attr:`~solarian_agibot.action.AgibotAction.RESUME_CONTROL`, or the
      robot stands still for a while. ``motion`` is the robot playing one of
      its own animations; that one hands back by itself when the animation
      ends.
    - ``CONTROL_RESUMED``: Solarian moves the robot again.

    Clear of solarian-voice's 170s.
    """

    OPERATOR_TOOK_OVER = 160
    CONTROL_RESUMED = 161
