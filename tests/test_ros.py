import sys
import types

import pytest

from solarian_agibot import ros


class SingleThreadedExecutor:
    pass


class EventsExecutor:
    pass


@pytest.fixture
def fake_rclpy(monkeypatch):
    rclpy = types.ModuleType("rclpy")
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.executors", types.SimpleNamespace(SingleThreadedExecutor=SingleThreadedExecutor))
    monkeypatch.setitem(sys.modules, "rclpy.experimental", types.SimpleNamespace(EventsExecutor=EventsExecutor))


@pytest.fixture
def deployment(bundled_skill_config, monkeypatch):
    """Writes the active deployment, ``robot.yaml``, with the given keys."""
    path = bundled_skill_config.parent / "deployment" / "robot.yaml"
    path.parent.mkdir()
    monkeypatch.setenv("SOLARIAN_DEPLOYMENT", "robot")

    def write(**keys):
        path.write_text("".join(f"{key}: {value}\n" for key, value in keys.items()) or "{}\n")

    return write


@pytest.mark.parametrize(("keys", "executor"), [({}, SingleThreadedExecutor),
                                                ({ros.DEPLOYMENT_KEY: "single"}, SingleThreadedExecutor),
                                                ({ros.DEPLOYMENT_KEY: "events"}, EventsExecutor)])
def test_the_deployment_picks_the_executor_and_single_is_the_default(fake_rclpy, deployment, keys, executor):
    deployment(**keys)
    assert type(ros._make_executor()) is executor


def test_an_unknown_executor_is_refused(fake_rclpy, deployment):
    deployment(agibot_ros_executor="multi")
    with pytest.raises(ValueError, match="agibot_ros_executor: 'multi' in the deployment; use one of single, events"):
        ros._make_executor()


def test_events_without_an_events_executor_says_to_use_single(monkeypatch, fake_rclpy, deployment):
    # Humble's rclpy.experimental has no EventsExecutor.
    monkeypatch.setitem(sys.modules, "rclpy.experimental", types.SimpleNamespace())
    deployment(agibot_ros_executor="events")
    with pytest.raises(RuntimeError, match="from ROS 2 Jazzy on; .* set it to single"):
        ros._make_executor()


class FakeFuture:
    def __init__(self):
        self.answer = None

    def done(self):
        return self.answer is not None

    def result(self):
        return self.answer


class FakeClient:
    """With ``answer_on=(i, n)``, answers request ``i`` (0-based) once more than ``n`` are sent."""

    srv_name = "/fake/service"

    def __init__(self, available=True, answer=None, answer_on=None):
        self.available = available
        self.answer = answer
        self.answer_on = answer_on
        self.futures: list[FakeFuture] = []
        self.removed: list[FakeFuture] = []

    def wait_for_service(self, timeout_sec):
        return self.available

    def call_async(self, request):
        self.futures.append(FakeFuture())
        if self.answer_on is not None and len(self.futures) > self.answer_on[1]:
            self.futures[self.answer_on[0]].answer = self.answer
        return self.futures[-1]

    def remove_pending_request(self, future):
        self.removed.append(future)


class Header:
    stamp = None


@pytest.fixture(autouse=True)
def stamps(monkeypatch):
    stamps = iter(range(1000))
    monkeypatch.setattr(ros, "now_msg", lambda: next(stamps))


def test_a_late_answer_to_an_earlier_attempt_counts():
    # The first request is answered once the third is sent.
    client = FakeClient(answer="ok", answer_on=(0, 2))
    header = Header()

    assert ros.call(client, object(), header, attempts=5, timeout_s=0.01) == "ok"

    assert len(client.futures) == 3
    assert header.stamp == 2, "each attempt is stamped afresh"
    assert client.removed == client.futures[1:], "the unanswered ones are dropped"


def test_an_unavailable_service_times_out_before_sending():
    client = FakeClient(available=False)

    with pytest.raises(TimeoutError, match="/fake/service is not available"):
        ros.call(client, object(), Header())

    assert client.futures == []


def test_no_answer_times_out_after_every_attempt_and_drops_them():
    client = FakeClient()

    with pytest.raises(TimeoutError, match="did not answer in 3 attempts"):
        ros.call(client, object(), Header(), attempts=3, timeout_s=0.01, max_timeout_s=0.02)

    assert len(client.futures) == 3
    assert client.removed == client.futures
