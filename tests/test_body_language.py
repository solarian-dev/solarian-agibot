from types import SimpleNamespace

import pytest
from solarian.core.event import Event
from solarian_voice import VoiceEvent

import solarian_agibot.skills.body_language as body_language_module
from solarian_agibot.skills import BodyLanguageSkill

GESTURES = """
speed: 2.0
gestures:
  nod:
    keyframes:
      - {duration_s: 0.4, head: {pitch: 30.0}}
      - {duration_s: 0.4, head: {pitch: 0.0}}
  explain:
    keyframes:
      - {duration_s: 1.0, right_arm: {elbow: -10.0}, left_arm: {elbow: -10.0}}
      - {duration_s: 1.0, right_arm: {elbow: 70.0}, left_arm: {elbow: 70.0}}
"""

BODY_LANGUAGE = """
gestures:
  nod: {modules: [head], lead_s: 0.2}
  explain: {modules: [right_arm, left_arm], lead_s: 0.5}
"""


class Clock:
    def __init__(self):
        self.t = 100.0

    def monotonic(self):
        return self.t


class Base:
    def __init__(self):
        self.pose = [0.0, 0.0, 0.0]

    def latest(self):
        return {axis: SimpleNamespace(value=v) for axis, v in zip(("x", "y", "yaw"), self.pose)}


@pytest.fixture
def clock(bundled_skill_config, monkeypatch):
    (bundled_skill_config / "gesture.yaml").write_text(GESTURES, encoding="utf-8")
    (bundled_skill_config / "body_language.yaml").write_text(BODY_LANGUAGE, encoding="utf-8")
    clock = Clock()
    monkeypatch.setattr(body_language_module, "time", clock)
    return clock


@pytest.fixture
def skill(clock):
    base = Base()
    skill = BodyLanguageSkill(
        params={"voice": "voice", "odometry": "base"},
        observations={"base": base},
        action_queues={"head": object(), "right_arm": object(), "left_arm": object()},
    )
    skill.base = base
    skill.setup()
    return skill


def gesture(name, plays_at, during="speaking", source="voice"):
    return Event(type=VoiceEvent.GESTURE, source=source, data={"gesture": name, "while": during, "plays_at": plays_at})


def step(skill, clock, seconds=0.0, events=()):
    clock.t += seconds
    skill.events = list(events)
    action = skill.control_step(0.02)
    return {} if action is None else dict(action.data)


def test_it_claims_no_module_so_it_preempts_nothing(skill):
    assert skill.commanded_module_names() == set()
    assert BodyLanguageSkill.execution_place.value == "robot"
    assert BodyLanguageSkill.tool_spec({"voice": "voice"})["parameters"] == {"type": "object", "properties": {}}


def test_a_gesture_starts_its_lead_before_its_words(skill, clock):
    assert step(skill, clock, events=[gesture("nod", clock.t + 1.0)]) == {}
    assert step(skill, clock, 0.75) == {}

    moves = step(skill, clock, 0.05)

    assert set(moves) == {"head"}
    assert moves["head"]["data"] == {"pitch": {"value": 30.0}}
    assert moves["head"]["params"] == {"speed": 2.0}
    assert step(skill, clock, 0.2) == {}
    assert step(skill, clock, 0.2)["head"]["data"] == {"pitch": {"value": 0.0}}


def test_a_gesture_past_its_moment_is_dropped(skill, clock):
    assert step(skill, clock, events=[gesture("nod", clock.t - 1.5)]) == {}
    assert step(skill, clock, 1.0) == {}


def test_unknown_and_other_sources_gestures_are_ignored(skill, clock):
    events = [gesture("shrug", clock.t), gesture("nod", clock.t, source="other_voice")]
    assert step(skill, clock, events=events) == {}


def test_a_held_module_is_left_to_its_holder(skill, clock):
    skill.held_modules = {"right_arm"}

    moves = step(skill, clock, events=[gesture("explain", clock.t + 0.5)])

    assert set(moves) == {"left_arm"}


def test_a_module_taken_mid_gesture_is_released(skill, clock):
    assert set(step(skill, clock, events=[gesture("explain", clock.t + 0.5)])) == {"right_arm", "left_arm"}

    skill.held_modules = {"left_arm"}

    assert set(step(skill, clock, 1.0)) == {"right_arm"}


def speaking(started):
    kind = VoiceEvent.SPEAKING_STARTED if started else VoiceEvent.SPEAKING_ENDED
    return Event(type=kind, source="voice", data={"text": "", "interrupted": False})


def test_a_pose_lasts_until_the_robot_has_said_its_words(skill, clock):
    skill.held_modules = {"right_arm"}
    step(skill, clock)
    skill.held_modules = set()
    step(skill, clock, 0.1)

    step(skill, clock, 0.5, events=[speaking(True)])
    step(skill, clock, 3.0)
    assert set(step(skill, clock, events=[gesture("explain", clock.t + 0.5)])) == {"left_arm"}

    step(skill, clock, 0.1, events=[speaking(False)])
    step(skill, clock, 1.0, events=[speaking(True)])
    step(skill, clock, 2.5)
    assert "right_arm" not in step(skill, clock, events=[gesture("explain", clock.t + 0.5)]), "a pause is not the end"

    step(skill, clock, 0.1, events=[speaking(False)])
    step(skill, clock, 2.5, events=[speaking(True)])
    step(skill, clock, 1.0)
    assert "right_arm" in step(skill, clock, events=[gesture("explain", clock.t + 0.5)])


def test_a_pose_long_before_the_words_only_rests(skill, clock):
    skill.held_modules = {"right_arm", "left_arm"}
    step(skill, clock)
    skill.held_modules = set()
    step(skill, clock, 0.1)

    step(skill, clock, 2.5, events=[speaking(True)])
    step(skill, clock, 0.5)
    assert set(step(skill, clock, events=[gesture("explain", clock.t + 0.5)])) == {"right_arm", "left_arm"}


def test_the_arms_keep_still_while_the_base_walks(skill, clock):
    for _ in range(30):
        skill.base.pose[0] += 0.004
        step(skill, clock, 0.02)

    moves = step(skill, clock, events=[gesture("explain", clock.t + 0.5), gesture("nod", clock.t + 0.2)])

    assert set(moves) == {"head"}


def test_walking_counts_a_moment_after_the_base_stops(skill, clock):
    for _ in range(30):
        skill.base.pose[2] += 0.02
        step(skill, clock, 0.02)
    for _ in range(25):
        step(skill, clock, 0.02)
    assert step(skill, clock, events=[gesture("explain", clock.t + 0.5)]) == {}

    for _ in range(50):
        step(skill, clock, 0.02)
    assert set(step(skill, clock, events=[gesture("explain", clock.t + 0.5)])) == {"right_arm", "left_arm"}


def test_a_module_rests_between_gestures(skill, clock):
    assert step(skill, clock, events=[gesture("nod", clock.t + 0.2)])
    assert step(skill, clock, 0.4)
    step(skill, clock, 0.4)

    assert step(skill, clock, 0.5, events=[gesture("nod", clock.t + 0.7)]) == {}, "the head is resting"
    assert step(skill, clock, 1.6, events=[gesture("nod", clock.t + 1.6)])


def test_a_new_gesture_waits_for_the_one_playing(skill, clock):
    assert step(skill, clock, events=[gesture("nod", clock.t + 0.2)])

    assert step(skill, clock, 0.1, events=[gesture("nod", clock.t + 0.3)]) == {}


def test_an_interruption_drops_the_gestures_for_words_not_said(skill, clock):
    cut = Event(type=VoiceEvent.SPEAKING_ENDED, source="voice", data={"text": "", "interrupted": True})
    events = [gesture("nod", clock.t + 1.0), gesture("explain", clock.t + 1.0, during="listening"), cut]

    step(skill, clock, events=events)
    moves = step(skill, clock, 0.6)

    assert set(moves) == {"right_arm", "left_arm"}, "a listening gesture is not the robot's words"
