"""Reflexive body language: the gestures the voice chooses, in time with its words."""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from typing import Any, Mapping

from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode, ExecutionPlace
from solarian.core.skill import Skill
from solarian_voice import VoiceEvent

from solarian_agibot.skills.gesture import GestureSkill
from solarian_agibot.skills.keyframes import KeyframePlayer

logger = logging.getLogger(__name__)

#: Seconds of odometry the walking check looks back over.
_WALKING_WINDOW_S = 0.5


class BodyLanguageSkill(Skill):
    """Play each ``GESTURE`` the voice module emits on whichever of its modules is free.

    It claims no module (``params`` holds no writer key), so it preempts
    nothing and nothing has to stop it: before each keyframe it leaves out
    the modules another skill holds (:attr:`held_modules`), and the arms
    while the base walks. A module another skill lets go of while the robot
    talks, or up to ``gap_s`` before it starts, stays where it was put until
    the robot has been quiet for ``gap_s``: a pose that goes with a sentence
    lasts the sentence.

    Runs on the robot, beside the voice module, so a gesture's ``plays_at``
    is on this process's clock and its keyframes go straight to the module
    queues.

    The keyframes are :class:`GestureSkill`'s, from ``conf/skills/gesture.yaml``.
    ``conf/skills/body_language.yaml`` says which modules each gesture plays
    on, how long before its words it starts (``lead_s``: the time from
    sending a keyframe to the pose being seen), and how long a module rests
    between gestures, since the voice suggests one on nearly every word.
    """

    execution_place = ExecutionPlace.ROBOT
    execution_mode = ExecutionMode.THREAD
    config_name = "body_language"
    config_filename = "body_language.yaml"
    ends_by_itself = False
    description = (
        "Reflexive body language: nods and hand movements in time with what the robot says "
        "and hears. Runs in the background and leaves alone whatever another action moves; "
        "stop it only to keep the robot completely still."
    )

    @classmethod
    def tool_spec(cls, params: Mapping[str, Any]) -> dict[str, Any]:
        spec = super().tool_spec(params)
        spec["parameters"] = {"type": "object", "properties": {}}
        return spec

    def setup(self):
        cfg = self.load_config()
        self.frequency = float(cfg["frequency"])
        self._gestures: dict[str, dict] = cfg.get("gestures") or {}
        self._gap_s = float(cfg["gap_s"])
        self._max_late_s = float(cfg["max_late_s"])
        self._still_while_walking = set(cfg.get("still_while_walking") or ())
        self._walking_speed = float(cfg["walking_speed"])
        self._walking_turn_speed = float(cfg["walking_turn_speed"])
        self._walking_hold_s = float(cfg["walking_hold_s"])
        gesture_cfg = GestureSkill.load_config()
        self._keyframes = {name: entry["keyframes"] for name, entry in (gesture_cfg.get("gestures") or {}).items()}
        self._speed = gesture_cfg.get("speed")
        #: Chosen gestures not yet started: their event data.
        self._pending: list[dict] = []
        self._playing: list[KeyframePlayer] = []
        #: When each module may start its next gesture.
        self._rest_until: dict[str, float] = {}
        self._poses: deque[tuple[float, tuple[float, float, float]]] = deque()
        self._walked_at = -math.inf
        self._speaking = False
        #: Modules another skill held at the last step.
        self._was_held: set[str] = set()
        #: Modules another skill let go of. If the robot speaks before their
        #: rest is over, they stay put until it has been quiet for ``gap_s``.
        self._kept: set[str] = set()

    def control_step(self, dt):
        now = time.monotonic()
        walking = self._walking(now)
        voice = self.params["voice"]
        for event in self.events:
            if event.source != voice:
                continue
            if int(event.type) == VoiceEvent.GESTURE:
                self._pending.append(dict(event.data))
            elif int(event.type) == VoiceEvent.SPEAKING_STARTED:
                self._speaking = True
                # Speech within the rest goes with the pose, or is the same speech going on.
                for module in list(self._kept):
                    if now < self._rest_until.get(module, -math.inf):
                        self._rest_until[module] = math.inf
                    else:
                        self._kept.discard(module)
            elif int(event.type) == VoiceEvent.SPEAKING_ENDED:
                self._speaking = False
                for module in self._kept:
                    self._rest_until[module] = now + self._gap_s
                if event.data.get("interrupted"):
                    self._pending = [g for g in self._pending if g.get("while") != "speaking"]

        for module in self._was_held - self.held_modules:
            self._kept.add(module)
            self._rest_until[module] = math.inf if self._speaking else now + self._gap_s
        self._was_held = set(self.held_modules)

        for gesture in sorted(self._pending, key=lambda g: float(g["plays_at"])):
            plays_at = float(gesture["plays_at"])
            spec = self._gestures.get(gesture["gesture"]) or {}
            if now < plays_at - float(spec.get("lead_s", 0.0)):
                continue
            self._pending.remove(gesture)
            if now > plays_at + self._max_late_s:
                continue
            modules = [m for m in spec.get("modules") or () if self._free(m, now, walking)]
            keyframes = self._keyframes.get(gesture["gesture"])
            if modules and keyframes:
                logger.debug("Body language: %s on %s, %.2f s after its words", gesture["gesture"], modules, now - plays_at)
                self._playing.append(KeyframePlayer(keyframes, modules, self._speed, now))
                for module in modules:
                    self._rest_until[module] = math.inf

        moves: dict[str, dict] = {}
        for player in list(self._playing):
            for module in list(player.modules):
                if module in self.held_modules or (walking and module in self._still_while_walking):
                    logger.debug("Body language: %s left %s", "held" if module in self.held_modules else "walking", module)
                    player.release(module)
                    self._rest_until[module] = now + self._gap_s
            moves.update(player.step(now))
            if player.finished(now) or not player.modules:
                self._playing.remove(player)
                for module in player.modules:
                    self._rest_until[module] = now + self._gap_s
        if not moves:
            return None
        return Action(action_type=ActionType.MODULE_ACTION, data=moves)

    def _free(self, module: str, now: float, walking: bool) -> bool:
        return (
            module in self.action_queues
            and module not in self.held_modules
            and not (walking and module in self._still_while_walking)
            and now >= self._rest_until.get(module, -math.inf)
        )

    def _walking(self, now: float) -> bool:
        """Whether the base moved over the last half second, or stopped too recently to tell."""
        buffer = self.observations.get(self.params.get("odometry"))
        obs = None if buffer is None else buffer.latest()
        if obs is not None:
            try:
                pose = tuple(float(obs[axis].value) for axis in ("x", "y", "yaw"))
            except (KeyError, AttributeError, TypeError, ValueError):
                pose = None
            if pose is not None:
                self._poses.append((now, pose))
                while self._poses and now - self._poses[0][0] > _WALKING_WINDOW_S:
                    self._poses.popleft()
                (t0, (x0, y0, yaw0)), (t1, (x1, y1, yaw1)) = self._poses[0], self._poses[-1]
                if t1 - t0 >= _WALKING_WINDOW_S / 2:
                    speed = math.hypot(x1 - x0, y1 - y0) / (t1 - t0)
                    turn = abs(math.remainder(yaw1 - yaw0, math.tau)) / (t1 - t0)
                    if speed > self._walking_speed or turn > self._walking_turn_speed:
                        self._walked_at = now
        return now - self._walked_at < self._walking_hold_s
