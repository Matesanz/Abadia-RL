"""Gymnasium environment on top of the VIGASOCO engine."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from . import _engine, data
from .actions import ACTIONS, Action
from .observations import GUILLERMO, NUM_CHARACTERS, NUM_PHRASES, Observer, VisibleObserver


@dataclass(frozen=True)
class Rewards:
    """Reward weights. Set one to zero to disable it."""

    # Per progress point: +1 per hour of the day, +4 per bonus. When the abbot decides to expel
    # Guillermo the game also moves to the next hour: that advance is not paid.
    progress: float = 10.0
    obsequium: float = 0.15  # per point won or lost (ranges from 0 to 31)
    new_screen: float = 0.3  # first visit to a screen in the episode
    abbot_zone: float = 0.5  # per zone of 8x8 cells the abbot steps on with Guillermo near
    script_phrase: float = 3.0  # first time the abbot says each phrase of the welcome
    failure: float = -2.0
    completed: float = 100.0


ABBOT = 3  # index in the character table
SCRIPT_PHRASES = frozenset({1, 2, 3, 7})
SCOLDING_PHRASE = 8  # «Os ordeno que vengáis» ("I order you to come")
SCOLDING_STEPS = 20  # while he scolds him it is the abbot who chases Guillermo, and that is not rewarded


def progress(state: dict[str, Any]) -> int:
    """Mission points as the game computes them, without rounding down to zero below 5."""
    if state["completed"]:
        return 100
    return 7 * (state["day"] - 1) + state["hour"] + 4 * (state["bonus"] & 0xFFFF).bit_count()


class AbadiaEnv(gym.Env):
    """A game of La Abadía del Crimen.

    The engine uses global variables, so only one environment can be open per process.
    To play several games at once use SubprocVecEnv or AsyncVectorEnv.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}  # the original: 8.3 frames per second, 2 per action
    _open_env: tuple[int, AbadiaEnv] | None = None

    def __init__(
        self,
        render_mode: str | None = None,
        actions: Sequence[Action] = ACTIONS,
        observer: Observer | None = None,
        rewards: Rewards = Rewards(),
        frames_per_action: int = 2,
        max_initial_waits: int = 30,
    ) -> None:
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"unsupported render_mode: {render_mode}")
        if frames_per_action < 1:
            raise ValueError("frames_per_action must be at least 1")
        other = AbadiaEnv._open_env
        if other is not None and other[0] == os.getpid():
            raise RuntimeError(
                "There is already an open game in this process. Close it with close() "
                "or use SubprocVecEnv / AsyncVectorEnv."
            )
        self.render_mode = render_mode
        self.actions = tuple(Action(a) for a in actions)
        self.observer = observer or VisibleObserver()
        self.rewards = rewards
        self.frames_per_action = frames_per_action
        self.max_initial_waits = max_initial_waits
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation_space = self.observer.space
        self._characters = np.zeros((NUM_CHARACTERS, 6), np.int32)
        self._state: dict[str, Any] = {}
        self._progress = 0
        self._abbot_zones: set[tuple[int, int, int, int]] = set()
        self._script_phrases: set[int] = set()
        self._scolding = 0
        self._phrases: list[int] = []
        self._last_phrase = NUM_PHRASES
        self._parchment_read = False
        self._now: tuple[int, int] | None = None
        self._hour_steps = 0  # how long the current hour has lasted
        self._screens: set[tuple[int, int]] = set()

        _engine.start(str(data.check()))
        _engine.draw(render_mode is not None or self.observer.needs_image)
        AbadiaEnv._open_env = (os.getpid(), self)

    def _read(self) -> None:
        self._state = _engine.state()
        _engine.characters(self._characters)
        self._phrases = _engine.phrases()
        if self._phrases:
            self._last_phrase = self._phrases[-1]
            self._parchment_read |= 0 in self._phrases  # phrase 0 is the one on the parchment
        now = self._state["day"], self._state["hour"]
        self._hour_steps = self._hour_steps + 1 if now == self._now else 0
        self._now = now
        self._state["hour_steps"] = self._hour_steps
        self._state["last_phrase"] = self._last_phrase
        self._state["numeral_read"] = self._state["roman_numeral"] if self._parchment_read else 0

    def _info(self) -> dict[str, Any]:
        _, x, y, height, orientation, objects = self._characters[GUILLERMO].tolist()
        return {
            **self._state,
            "progress": self._progress,
            "x": x, "y": y, "height": height, "orientation": orientation, "objects": objects,
            "screens_visited": len(self._screens),
            "abbot_zones": len(self._abbot_zones),
            "phrases": self._phrases,
            "parchment_read": self._parchment_read,
        }

    def _begin(self, options: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        self._last_phrase = options.get("last_phrase", NUM_PHRASES)
        self._parchment_read = options.get("parchment_read", False)
        self._now = None
        self._read()
        self._hour_steps = self._state["hour_steps"] = options.get("hour_steps", 0)
        self._screens = {(self._state["floor"], self._state["screen"])}
        self._progress = progress(self._state)
        self._abbot_zones, self._script_phrases, self._scolding = set(), set(), 0
        return self.observer.observe(self._state, self._characters), self._info()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """`options={"game": text}` starts from a game returned by `save()`.

        The engine does not save what has been heard: `last_phrase` and `parchment_read` can be given too.
        Nor how long the current hour has lasted, which is given with `hour_steps`.
        """
        super().reset(seed=seed)
        _engine.reset(int(self.np_random.integers(2**31)))
        if options and "game" in options:
            self._load(options["game"])
        elif self.max_initial_waits:
            # The game is almost deterministic: waiting a random while avoids memorizing one game.
            waits = int(self.np_random.integers(self.max_initial_waits + 1))
            _engine.step(Action.NOOP, 2 * waits)
        return self._begin(options or {})

    def step(self, action):
        before = self._state
        _engine.step(int(self.actions[int(action)]), self.frames_per_action)
        self._read()
        now, r = self._state, self.rewards

        reward = 0.0
        if not now["completed"] and not now["expelled"]:
            reward += r.progress * (progress(now) - self._progress)
            self._progress = progress(now)
        reward += r.obsequium * (now["obsequium"] - before["obsequium"])
        screen = (now["floor"], now["screen"])
        # If Guillermo stands still the camera follows others: those screens do not count.
        if now["camera"] == 0 and screen not in self._screens:
            self._screens.add(screen)
            reward += r.new_screen
        reward += self._abbot_reward()
        terminated = now["failed"] or now["completed"]
        if terminated:  # the engine also sets "failed" when the investigation is completed
            reward += r.completed if now["completed"] else r.failure
        obs = self.observer.observe(now, self._characters)
        return obs, float(reward), terminated, False, self._info()

    def _abbot_reward(self) -> float:
        """Reward for accompanying the abbot and listening to his welcome."""
        r = self.rewards
        new = SCRIPT_PHRASES.intersection(self._phrases) - self._script_phrases
        self._script_phrases |= new
        reward = r.script_phrase * len(new)
        self._scolding = SCOLDING_STEPS if SCOLDING_PHRASE in self._phrases else max(0, self._scolding - 1)
        if self._scolding:
            return reward
        _, gx, gy, gheight, *_ = self._characters[GUILLERMO].tolist()
        _, x, y, height, *_ = self._characters[ABBOT].tolist()
        zone = (self._state["day"], self._state["hour"], x >> 3, y >> 3)
        near = max(abs(x - gx), abs(y - gy)) <= 10 and abs(height - gheight) < 8
        if near and zone not in self._abbot_zones:
            self._abbot_zones.add(zone)
            reward += r.abbot_zone
        return reward

    def render(self):
        if self.render_mode is None:
            return None
        image = np.zeros((200, 320, 3), np.uint8)
        _engine.image(image)
        return image

    def save(self) -> str:
        """Current game as text, in the engine's format."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "game"
            _engine.save(str(path))
            return path.read_bytes().decode("latin-1")

    @staticmethod
    def _load(game: str) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "game"
            path.write_bytes(game.encode("latin-1"))
            _engine.load(str(path))

    def close(self) -> None:
        if AbadiaEnv._open_env is not None and AbadiaEnv._open_env[1] is self:
            AbadiaEnv._open_env = None
