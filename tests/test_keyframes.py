from types import SimpleNamespace

import numpy as np
import pytest
from solarian.core.action import ActionType

from solarian_agibot.skills.keyframes import KeyframePlayer, plan_path

KEYFRAMES = [
    {"duration_s": 1.0, "arm": {"a": 40.0, "b": -10.0}},
    {"duration_s": 0.5, "arm": {"a": 60.0, "b": -30.0}, "head": {"yaw": 5.0}},
    {"duration_s": 1.0, "arm": {"a": 20.0, "b": -30.0}},
]


class Buffer:
    def __init__(self, **joints):
        self.joints = joints

    def latest(self):
        return {joint: SimpleNamespace(value=v) for joint, v in self.joints.items()} if self.joints else None


def sampled(path, dt=0.001):
    t = np.arange(0.0, path.end + dt, dt)
    return t, np.array([path(x) for x in t])


def test_the_path_starts_where_the_arm_stands_and_reaches_each_keyframe_when_the_next_is_sent():
    path = plan_path(KEYFRAMES, 0, "arm", {"a": 0.0, "b": 0.0})

    assert path(0.0) == pytest.approx([0.0, 0.0])
    assert path(1.0) == pytest.approx([40.0, -10.0])
    assert path(1.5) == pytest.approx([60.0, -30.0])
    assert path(2.5) == pytest.approx([20.0, -30.0])
    assert path.end == pytest.approx(2.5)


def test_the_path_starts_and_ends_at_rest_and_its_velocity_is_continuous():
    path = plan_path(KEYFRAMES, 0, "arm", {"a": 0.0, "b": 0.0})
    t, q = sampled(path)
    v = np.diff(q, axis=0) / np.diff(t)[:, None]

    assert np.abs(v[:5]).max() < 1.0
    assert np.abs(v[-5:]).max() < 1.0
    # A joint moving the same way through a keyframe does not stop there.
    assert v[int(1.0 / 0.001), 0] > 20.0
    # No step in velocity: the largest change per millisecond is small.
    assert np.abs(np.diff(v, axis=0)).max() < 0.5


def test_a_joint_never_goes_past_a_keyframe():
    path = plan_path(KEYFRAMES, 0, "arm", {"a": 0.0, "b": 0.0})
    _, q = sampled(path)

    assert q[:, 0].min() >= 0.0 and q[:, 0].max() <= 60.0
    assert q[:, 1].min() >= -30.0 and q[:, 1].max() <= 0.0


def test_follow_through_delays_a_joint_and_lengthens_the_path():
    lead = plan_path(KEYFRAMES, 0, "arm", {"a": 0.0, "b": 0.0})
    path = plan_path(KEYFRAMES, 0, "arm", {"a": 0.0, "b": 0.0}, {"b": 0.1})

    assert path.end == pytest.approx(2.6)
    assert path(1.1)[1] == pytest.approx(lead(1.0)[1])
    assert path(1.1)[0] == pytest.approx(lead(1.1)[0])


def test_a_module_that_joins_late_starts_when_its_first_keyframe_is_sent():
    path = plan_path(KEYFRAMES, 1, "head", {"yaw": 0.0})

    assert path(1.5) == pytest.approx([5.0])
    assert path.end == pytest.approx(1.5)


def play(player, until, dt=0.02, t=100.0):
    moves = []
    while t <= until:
        moves.append((t, player.step(t)))
        t += dt
    return moves


def test_a_streamed_module_gets_a_servo_target_every_step_and_the_rest_joint_moves():
    player = KeyframePlayer(KEYFRAMES, ["arm", "head"], 1.0, 100.0, streamed=["arm"],
                            observations={"arm": Buffer(a=0.0, b=0.0)})

    moves = play(player, 102.6)

    arm = [m["arm"] for _, m in moves if "arm" in m]
    assert all(m["action_type"] == ActionType.SERVO_J for m in arm)
    assert all("arm" in m for t, m in moves if t < 102.5)
    assert arm[-1]["data"] == {"a": {"value": pytest.approx(20.0)}, "b": {"value": pytest.approx(-30.0)}}
    head = [m["head"] for _, m in moves if "head" in m]
    assert [m["action_type"] for m in head] == [ActionType.MOVE_J]
    assert player.finished(102.6)
    assert player.step(102.7) == {}


def test_the_player_waits_for_the_last_delayed_joint():
    player = KeyframePlayer(KEYFRAMES, ["arm"], None, 100.0, streamed=["arm"], follow_through_s={"b": 0.2},
                            observations={"arm": Buffer(a=0.0, b=0.0)})
    play(player, 102.52)

    assert not player.finished(102.52)
    play(player, 102.72, t=102.54)
    assert player.finished(102.72)


def test_a_released_module_stops_streaming():
    player = KeyframePlayer(KEYFRAMES, ["arm"], None, 100.0, streamed=["arm"],
                            observations={"arm": Buffer(a=0.0, b=0.0)})
    assert "arm" in player.step(100.0)

    player.release("arm")

    assert player.step(100.1) == {}


def test_a_streamed_module_without_a_reading_plays_joint_moves():
    player = KeyframePlayer(KEYFRAMES, ["arm"], None, 100.0, streamed=["arm"], observations={"arm": Buffer()})

    first = player.step(100.0)["arm"]

    assert first["action_type"] == ActionType.MOVE_J
    assert first["data"] == {"a": {"value": 40.0}, "b": {"value": -10.0}}
