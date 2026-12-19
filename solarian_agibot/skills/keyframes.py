"""Playing a gesture: timed joint keyframes, as ``conf/skills/gesture.yaml`` defines them."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from solarian.core.action import ActionType

logger = logging.getLogger(__name__)

#: Streamed modules already reported as falling back to joint moves.
_WARNED: set[str] = set()


def _tangents(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Each joint's velocity at each knot.

    Zero at both ends and wherever a joint turns back; elsewhere the weighted
    harmonic mean of the slopes on either side (Fritsch-Carlson, as PCHIP),
    which keeps a joint moving the same way through a keyframe it passes.
    """
    h = np.diff(times)[:, None]
    slopes = np.diff(values, axis=0) / h
    velocities = np.zeros_like(values)
    if len(h) > 1:
        before, after = slopes[:-1], slopes[1:]
        w_before, w_after = 2.0 * h[1:] + h[:-1], h[1:] + 2.0 * h[:-1]
        same_way = before * after > 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = (w_before + w_after) / (w_before / before + w_after / after)
        velocities[1:-1] = np.where(same_way, mean, 0.0)
    return velocities


class JointPath:
    """One module's way through its keyframes: joint values over time, by joint.

    Between two keyframes each joint follows a quintic with the knots'
    velocities (:func:`_tangents`) and no acceleration at them, so a segment
    from rest to rest is a minimum-jerk move and a keyframe passed on the way
    is passed without stopping. A joint never goes past either end of a
    segment. ``lags`` (s, by joint) delay a joint along the path, as an
    elbow and wrist trail the shoulder; the path lasts until the most
    delayed joint arrives (:attr:`end`).
    """

    def __init__(self, joints: list[str], times, values, lags=None):
        self.joints = list(joints)
        self.times = np.asarray(times, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.velocities = _tangents(self.times, self.values)
        self.lags = np.zeros(len(self.joints)) if lags is None else np.asarray(lags, dtype=float)
        self.end = float(self.times[-1] + self.lags.max(initial=0.0))

    def __call__(self, t: float) -> np.ndarray:
        """The joints' values ``t`` seconds into the path."""
        t = np.clip(t - self.lags, self.times[0], self.times[-1])
        i = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 2)
        joint = np.arange(len(self.joints))
        h = self.times[i + 1] - self.times[i]
        s = (t - self.times[i]) / h
        s3 = s ** 3
        s4, s5 = s3 * s, s3 * s * s
        p0, p1 = self.values[i, joint], self.values[i + 1, joint]
        v0, v1 = self.velocities[i, joint] * h, self.velocities[i + 1, joint] * h
        q = (p0 * (1.0 - 10.0 * s3 + 15.0 * s4 - 6.0 * s5)
             + v0 * (s - 6.0 * s3 + 8.0 * s4 - 3.0 * s5)
             + p1 * (10.0 * s3 - 15.0 * s4 + 6.0 * s5)
             + v1 * (-4.0 * s3 + 7.0 * s4 - 3.0 * s5))
        return np.clip(q, np.minimum(p0, p1), np.maximum(p0, p1))


def plan_path(
    keyframes: list[Mapping],
    first: int,
    module: str,
    start: Mapping[str, float],
    follow_through_s: Mapping[str, float] | None = None,
) -> JointPath:
    """The path ``module`` follows from ``start`` once keyframe ``first`` is sent, at time 0.

    It reaches each of its keyframes when the gesture sends its next one, and
    its last when the gesture ends: the time a joint move per keyframe had.
    """
    frames = [k for k in range(first, len(keyframes)) if module in keyframes[k]]
    # Strictly increasing knots: a keyframe of no duration still takes a moment.
    durations = [max(float(frame.get("duration_s", 1.0)), 1e-3) for frame in keyframes[first:]]
    sent = np.concatenate([[0.0], np.cumsum(durations)])
    arrivals = [sent[k - first] for k in frames[1:]] + [sent[-1]]
    joints = list(keyframes[frames[0]][module])
    rows = [[float(start[joint]) for joint in joints]]
    for k in frames:
        rows.append([float(keyframes[k][module].get(joint, previous)) for joint, previous in zip(joints, rows[-1])])
    lags = [float((follow_through_s or {}).get(joint, 0.0)) for joint in joints]
    return JointPath(joints, [0.0, *arrivals], rows, lags)


class KeyframePlayer:
    """Says which joint moves are due, keyframe by keyframe.

    Each keyframe is a ``MOVE_J`` of the modules it names, sent ``duration_s``
    after the previous one; only ``modules`` are moved. A keyframe gives
    every joint of each module it moves: an arm ignores a joint move that
    leaves one out.

    A module in ``streamed`` instead follows one :class:`JointPath` through
    all its keyframes, from where ``observations`` (module name to buffer)
    say it stands when its first keyframe is due, sent as a ``SERVO_J``
    every step. ``follow_through_s`` delays joints along it, by name. A
    streamed module with no reading of each joint it moves gets joint moves.
    """

    def __init__(
        self,
        keyframes: list[Mapping],
        modules: Iterable[str],
        speed: float | None,
        start: float,
        streamed: Iterable[str] = (),
        follow_through_s: Mapping[str, float] | None = None,
        observations: Mapping[str, Any] | None = None,
    ):
        self.keyframes = list(keyframes)
        self.modules = set(modules)
        self.speed = speed
        self.streamed = set(streamed)
        self.follow_through_s = dict(follow_through_s or {})
        self.observations = observations or {}
        self._next = 0
        self._next_at = start
        #: The streamed modules following a path: when it began, and the path.
        self._paths: dict[str, tuple[float, JointPath]] = {}
        #: Every module that was given a path, so none of its keyframes is also sent as a move.
        self._planned: set[str] = set()

    def step(self, now: float) -> dict[str, dict]:
        """The moves due at ``now``, by module; empty when nothing is due."""
        moves = {}
        if self._next < len(self.keyframes) and now >= self._next_at:
            index = self._next
            frame = self.keyframes[index]
            self._next += 1
            self._next_at = now + float(frame.get("duration_s", 1.0))
            params = {} if self.speed is None else {"speed": float(self.speed)}
            for module in sorted(self.modules):
                if module not in frame or module in self._planned:
                    continue
                if module in self.streamed:
                    start = self._reading(module, frame[module])
                    if start is not None:
                        self._paths[module] = (now, plan_path(self.keyframes, index, module, start, self.follow_through_s))
                        self._planned.add(module)
                        continue
                moves[module] = {
                    "action_type": ActionType.MOVE_J,
                    "data": {joint: {"value": float(value)} for joint, value in frame[module].items()},
                    "params": params,
                }
        for module, (began, path) in list(self._paths.items()):
            values = path(now - began)
            moves[module] = {
                "action_type": ActionType.SERVO_J,
                "data": {joint: {"value": float(value)} for joint, value in zip(path.joints, values)},
                "params": {},
            }
            if now - began >= path.end:
                del self._paths[module]
        return moves

    def finished(self, now: float) -> bool:
        """True once the last keyframe has had its time and every path has arrived."""
        return self._next >= len(self.keyframes) and now >= self._next_at and not self._paths

    def release(self, module: str) -> None:
        """Stop moving ``module``, for the rest of the gesture."""
        self.modules.discard(module)
        self._paths.pop(module, None)

    def _reading(self, module: str, joints: Iterable[str]) -> dict[str, float] | None:
        """``module``'s joints where it stands, normalized; None without a reading of each."""
        buffer = self.observations.get(module)
        obs = None if buffer is None else buffer.latest()
        try:
            return {joint: float(obs[joint].value) for joint in joints}
        except (KeyError, AttributeError, TypeError, ValueError):
            if module not in _WARNED:
                _WARNED.add(module)
                logger.warning("Gesture: no reading of %s's joints; it plays its keyframes as joint moves", module)
            return None
