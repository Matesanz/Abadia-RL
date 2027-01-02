"""Gymnasium environment for La Abadía del Crimen."""

import gymnasium as gym

from .actions import ACTIONS, Action
from .environment import AbadiaEnv, Rewards
from .observations import ImageObserver, Observer, VisibleObserver

__all__ = [
    "ACTIONS", "Action", "AbadiaEnv", "Observer", "ImageObserver",
    "VisibleObserver", "Rewards",
]

gym.register(id="Abadia-v0", entry_point="abadia_rl.environment:AbadiaEnv", max_episode_steps=20_000)
