import math
from types import SimpleNamespace

import numpy as np
import pytest

from solarian.core.action import ActionType
from solarian.core.skill import SkillFailed
from solarian_agibot.action import AgibotAction
from solarian_agibot.skills import DriveSkill, HandOverSkill, WalkSkill


class Buffer:
    def __init__(self, sample=None):
        self.sample = sample

    def latest(self):
        return self.sample


def twist_of(action, module="base"):
    entry = action.data[module]
    assert entry["action_type"] == ActionType.SET_VELOCITY
    return np.array([entry["params"][k] for k in ("vx", "vy", "wz")])


class Odometry:
    """A base that does exactly what it is told, integrated in its odometry frame."""

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.pose = np.array([x, y, yaw])
        self.buffer = Buffer()
        self._publish()

    def _publish(self):
        self.buffer.sample = {axis: SimpleNamespace(value=v) for axis, v in zip(("x", "y", "yaw"), self.pose)}

    def apply(self, twist, dt):
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        vx, vy, wz = twist
        self.pose += dt * np.array([c * vx - s * vy, s * vx + c * vy, wz])
        self._publish()


def walk(odometry, seconds=20.0, **params):
    skill = WalkSkill(observations={"base": odometry.buffer}, params={"base": "base", **params})
    skill.setup()
    dt = 1.0 / skill.frequency
    for _ in range(round(seconds / dt)):
        action = skill.control_step(dt)
        odometry.apply(twist_of(action), dt)
        if skill.finished:
            return skill, twist_of(action)
    raise AssertionError(f"walk did not finish; pose {odometry.pose}")


def test_walk_reaches_a_goal_relative_to_the_starting_pose():
    odometry = Odometry(x=1.0, y=2.0, yaw=math.pi / 2)
    _, last = walk(odometry, forward_m=0.5, lateral_m=0.2)
    # Facing +y: forward is +y, the robot's left is -x.
    assert odometry.pose[:2] == pytest.approx([0.8, 2.5], abs=0.03)
    assert np.array_equal(last, np.zeros(3))


class SteppingOdometry(Odometry):
    """A base that, like the X2, does not move for a twist under 0.2 m/s or 0.1 rad/s."""

    def apply(self, twist, dt):
        super().apply(np.where(np.abs(twist) >= [0.2, 0.2, 0.1], twist, 0.0), dt)


def test_walk_gets_there_on_a_base_that_does_not_step_for_slow_twists():
    odometry = SteppingOdometry()
    _, last = walk(odometry, forward_m=0.5, lateral_m=-0.2, turn_deg=20)
    assert odometry.pose[:2] == pytest.approx([0.5, -0.2], abs=0.03)
    assert math.degrees(odometry.pose[2]) == pytest.approx(20, abs=3)
    assert np.array_equal(last, np.zeros(3))


def test_walk_turns_the_short_way_across_pi():
    odometry = Odometry(yaw=math.radians(170))
    walk(odometry, turn_deg=30)
    assert math.degrees(odometry.pose[2]) == pytest.approx(200, abs=3)


def test_walk_caps_distance_and_turn_at_the_config_limits():
    odometry = Odometry()
    walk(odometry, seconds=60.0, forward_m=10.0, turn_deg=-720)
    cfg = WalkSkill.load_config()
    assert np.hypot(*odometry.pose[:2]) <= cfg["max_distance_m"] + 0.03
    assert math.degrees(odometry.pose[2]) == pytest.approx(-cfg["max_turn_deg"], abs=3)


def test_walk_streams_no_faster_than_the_configured_speeds():
    odometry = Odometry()
    skill = WalkSkill(observations={"base": odometry.buffer}, params={"base": "base", "forward_m": 1.0, "turn_deg": 90})
    skill.setup()
    twist = twist_of(skill.control_step(0.05))
    cfg = WalkSkill.load_config()
    assert np.hypot(*twist[:2]) <= cfg["speed"] + 1e-9
    assert abs(twist[2]) <= cfg["turn_speed"] + 1e-9


def test_walk_without_odometry_fails_once_its_time_is_up():
    skill = WalkSkill(observations={"base": Buffer()}, params={"base": "base", "forward_m": 0.1})
    skill.setup()
    assert skill.control_step(0.05) is None
    skill._give_up_at = 0.0
    with pytest.raises(SkillFailed, match="no pose"):
        skill.control_step(0.05)


def test_walk_tool_spec_bounds_its_parameters():
    spec = WalkSkill.tool_spec({"base": "base"})
    cfg = WalkSkill.load_config()
    assert spec["parameters"]["properties"]["forward_m"]["maximum"] == cfg["max_distance_m"]
    assert spec["parameters"]["properties"]["turn_deg"]["minimum"] == -cfg["max_turn_deg"]


def test_walk_writes_only_the_base():
    assert WalkSkill(params={"base": "base", "camera": "head_camera"}).commanded_module_names() == {"base"}


def test_hand_over_sends_one_hand_over_to_the_base_and_finishes():
    skill = HandOverSkill(params={"base": "base"})
    action = skill.control_step(0.05)

    assert skill.finished
    assert action.data["base"]["action_type"] == AgibotAction.HAND_OVER
    assert skill.commanded_module_names() == {"base"}


def drive_with(held):
    keyboard = Buffer({"held_keys": frozenset(held)})
    skill = DriveSkill(observations={"keyboard": keyboard}, params={"base": "base"})
    skill.setup()
    return skill, keyboard


def test_held_keys_add_up_to_the_twist():
    skill, _ = drive_with({"w", "a", "e"})
    cfg = DriveSkill.load_config()
    assert np.allclose(twist_of(skill.control_step(0.05)), [cfg["forward_speed"], cfg["lateral_speed"], -cfg["turn_speed"]])


def test_releasing_the_keys_sends_one_stop_then_nothing():
    skill, keyboard = drive_with({"w"})
    skill.control_step(0.05)
    keyboard.sample = {"held_keys": frozenset()}
    assert np.array_equal(twist_of(skill.control_step(0.05)), np.zeros(3))
    assert skill.control_step(0.05) is None


def test_no_keys_and_no_keyboard_send_nothing():
    skill, _ = drive_with(set())
    assert skill.control_step(0.05) is None
    skill = DriveSkill(observations={}, params={"base": "base"})
    skill.setup()
    assert skill.control_step(0.05) is None


def test_drive_runs_until_stopped():
    assert DriveSkill.ends_by_itself is False
