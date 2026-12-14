from solarian.core.event import EventType


class AgibotEvent(EventType):
    """What an Agibot humanoid's base module emits, with ``data``:

    - ``OPERATOR_TOOK_OVER``: a person took the robot with its remote or app,
      and Solarian stopped moving it. ``by`` is the robot's name for the
      input source that took walking (``rc`` for the remote, ``app_proxy``
      for the app), or ``mode`` when the motion mode changed outside
      Solarian. It stays stopped until
      :attr:`~solarian_agibot.action.AgibotAction.RESUME_CONTROL`.
    - ``CONTROL_RESUMED``: Solarian moves the robot again.

    Clear of solarian-voice's 170s.
    """

    OPERATOR_TOOK_OVER = 160
    CONTROL_RESUMED = 161
