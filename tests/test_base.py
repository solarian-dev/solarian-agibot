import math
import time

import numpy as np
import pytest

from solarian.core.action import ActionType, ModuleAction
from solarian.core.data import PosData, SpeedData
from solarian.core.execution import WorkerExit
from solarian.core.servo import Servo
from solarian_agibot.action import AgibotAction
from solarian_agibot.base import AgibotBaseConfig, AgibotBaseModule, body_to_world


class FakeBus:
    """Records the speed writes; reports ``yaw`` as whatever the test sets."""

    def __init__(self):
        self.writes: list[dict[str, float]] = []
        self.yaw = 0.0
        self.capture_timestamps: dict = {}

    def write(self, values, normalize=True):
        assert all(isinstance(v, SpeedData) for v in values.values())
        self.writes.append({name: v.value for name, v in values.items()})

    def read(self, data_type, names, normalize=True):
        assert data_type is PosData
        return {name: self.yaw if name == "yaw" else 0.0 for name in names}

    def configure(self, params, names):
        pass

    def enable_torque(self, names):
        pass

    def disable_torque(self, names):
        pass

    def disconnect(self):
        pass

    @property
    def last(self) -> np.ndarray:
        return np.array([self.writes[-1][axis] for axis in ("x", "y", "yaw")])


class Axis(Servo):
    bus_class = FakeBus
    default_mode = "raw"
    uses_motor_calibration = False

    pos = PosData()
    speed = SpeedData()


class Base(AgibotBaseModule):
    x = Axis()
    y = Axis()
    yaw = Axis()


def make_base(**overrides) -> tuple[Base, FakeBus]:
    cfg = AgibotBaseConfig(
        frequency=100.0,
        actuators={axis: {"id": i, "port": "/dev/null"} for i, axis in enumerate(("x", "y", "yaw"), 16)},
        **overrides,
    )
    base = Base(cfg, "base")
    bus = FakeBus()
    base.module_bus = bus
    base.is_connected = True
    return base, bus


def set_velocity(base, **twist):
    action = ModuleAction(action_type=AgibotAction.SET_VELOCITY, params=twist)
    return base._dispatch_action(action, time.monotonic())


def run(base, seconds: float):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        base.control_step()
        time.sleep(0.002)


def fast(**overrides):
    return make_base(max_linear_accel=100.0, max_angular_accel=100.0, **overrides)


def test_initialize_writes_a_standstill():
    base, bus = make_base()
    base.initialize()
    assert np.array_equal(bus.last, np.zeros(3))


def test_body_twist_is_written_in_the_odometry_frame():
    base, bus = fast()
    bus.yaw = math.pi / 2
    base.control_step()
    set_velocity(base, vx=0.2, wz=0.3)
    run(base, 0.05)
    # Facing +y, walking forward is moving along +y.
    assert np.allclose(bus.last, [0.0, 0.2, 0.3], atol=1e-9)


def test_body_to_world_rotates_the_linear_part_only():
    assert np.allclose(body_to_world(np.array([0.1, 0.2, 0.5]), math.pi), [-0.1, -0.2, 0.5])


def test_command_is_clamped_per_axis():
    base, _ = make_base(max_forward_speed=0.4, max_lateral_speed=0.2, max_angular_speed=0.6)
    set_velocity(base, vx=1.0, vy=-1.0, wz=5.0)
    assert np.allclose(base.target_twist, [0.4, -0.2, 0.6])


def test_acceleration_is_limited():
    base, _ = make_base(max_linear_accel=0.5)
    base.control_step()
    set_velocity(base, vx=0.3)
    time.sleep(0.01)
    base.control_step()
    # One tick of at most 2 / frequency seconds can add at most 0.5 * 0.02 m/s.
    assert 0.0 < base.twist[0] <= 0.5 * 0.02 + 1e-9


def test_stale_command_stops_the_base():
    base, bus = fast(command_timeout_s=0.05)
    base.control_step()
    set_velocity(base, vx=0.2)
    run(base, 0.03)
    assert base.twist[0] > 0.0
    run(base, 0.15)
    assert np.allclose(bus.last, 0.0)


@pytest.mark.parametrize("action_type", [ActionType.HOLD_SAFE, ActionType.CANCEL_TRAJECTORY, ActionType.STOP_J])
def test_stopping_actions_brake_to_zero(action_type):
    base, bus = fast()
    base.control_step()
    set_velocity(base, vx=0.2)
    run(base, 0.03)
    base._dispatch_action(ModuleAction(action_type=action_type), time.monotonic())
    run(base, 0.05)
    assert np.allclose(bus.last, 0.0)


@pytest.mark.parametrize("params", [{"vx": "fast"}, {"vx": float("nan")}])
def test_malformed_command_stops(params):
    base, _ = make_base()
    set_velocity(base, vx=0.2)
    set_velocity(base, **params)
    assert np.allclose(base.target_twist, 0.0)


def test_backlog_keeps_only_the_latest_twist():
    base, _ = make_base()
    actions = [ModuleAction(action_type=AgibotAction.SET_VELOCITY, params={"vx": v}) for v in (0.1, 0.2, 0.3)]
    assert [a.params["vx"] for a in base._coalesce_actions(actions)] == [0.3]


def test_teardown_stops_the_base():
    base, bus = fast()
    base.control_step()
    set_velocity(base, vx=0.2)
    run(base, 0.03)
    base.worker_teardown(WorkerExit.STOPPED)
    assert np.allclose(bus.last, 0.0)
