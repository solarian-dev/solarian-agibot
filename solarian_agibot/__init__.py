"""
solarian-agibot

What the Agibot humanoid plugins share: the walking base module (driven by
the core ``SET_VELOCITY``), its ``RESUME_CONTROL`` and ``HAND_OVER`` actions
and its events (a person
taking the robot over), and the walk, drive and hand-over skills. Gestures
and body language are solarian-move's and solarian-voice's, re-exported from
``solarian_agibot.skills`` for older imports. The robots
themselves (joints, models, buses) are in solarian-agibot-x2 and
solarian-agibot-a3.

Under a robot plugin's modules: ``ros`` (the shared node, its executor from
the deployment's ``agibot_ros_executor``, QoS, re-sent service calls),
``bridge`` (one bridge and one robot lock per process, the periodic thread,
smoothing, odometry), ``bus`` and ``actuator`` (joints normalized from the
model's limits), ``operator`` (a person taking the robot over and handing it
back), ``audio`` and ``echo`` (the speaker stream, the capture process, echo
cancellation) and ``camera`` (the latest frame). The A3 plugin builds on them;
the X2 plugin still has its own copy, and a fix to one may apply to the other.
"""

__version__ = "0.4.0"
