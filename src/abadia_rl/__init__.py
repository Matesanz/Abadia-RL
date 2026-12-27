"""Entorno de Gymnasium para La Abadía del Crimen."""

import gymnasium as gym

from .acciones import ACCIONES, Accion
from .entorno import AbadiaEnv, Recompensas
from .observaciones import Observador, ObservadorImagen, ObservadorVisible

__all__ = [
    "ACCIONES", "Accion", "AbadiaEnv", "Observador", "ObservadorImagen",
    "ObservadorVisible", "Recompensas",
]

gym.register(id="Abadia-v0", entry_point="abadia_rl.entorno:AbadiaEnv", max_episode_steps=20_000)
