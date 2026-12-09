"""Playing a gesture: timed joint keyframes, as ``conf/skills/gesture.yaml`` defines them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from solarian.core.action import ActionType


class KeyframePlayer:
    """Says which joint moves are due, keyframe by keyframe.

    Each keyframe is a ``MOVE_J`` of the modules it names, sent ``duration_s``
    after the previous one; only ``modules`` are moved. A keyframe gives
    every joint of each module it moves: an arm ignores a joint move that
    leaves one out.
    """

    def __init__(self, keyframes: list[Mapping], modules: Iterable[str], speed: float | None, start: float):
        self.keyframes = list(keyframes)
        self.modules = set(modules)
        self.speed = speed
        self._next = 0
        self._next_at = start

    def step(self, now: float) -> dict[str, dict]:
        """The moves due at ``now``, by module; empty between keyframes."""
        if self._next >= len(self.keyframes) or now < self._next_at:
            return {}
        frame = self.keyframes[self._next]
        self._next += 1
        self._next_at = now + float(frame.get("duration_s", 1.0))
        params = {} if self.speed is None else {"speed": float(self.speed)}
        return {
            module: {
                "action_type": ActionType.MOVE_J,
                "data": {joint: {"value": float(value)} for joint, value in frame[module].items()},
                "params": params,
            }
            for module in sorted(self.modules)
            if module in frame
        }

    def finished(self, now: float) -> bool:
        """True once the last keyframe has had its time."""
        return self._next >= len(self.keyframes) and now >= self._next_at

    def release(self, module: str) -> None:
        """Stop moving ``module``, for the rest of the gesture."""
        self.modules.discard(module)
