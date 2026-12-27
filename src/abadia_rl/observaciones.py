"""Observaciones intercambiables: cada observador define su espacio y cómo se rellena."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from gymnasium import spaces

from . import _motor

GUILLERMO, ADSO = 0, 1
NUM_PERSONAJES = 8


class Observador(Protocol):
    espacio: spaces.Space
    necesita_imagen: bool

    def observa(self, estado: dict[str, Any], personajes: np.ndarray) -> Any: ...


def _bits(valor: int, n: int) -> list[float]:
    return [float(valor >> i & 1) for i in range(n)]


def _uno_de(indice: int, n: int) -> list[float]:
    return [float(i == indice) for i in range(n)]


class ObservadorBasico:
    """Rejilla de la sala y un vector con lo que un jugador puede saber.

    `rejilla`: (2, 24, 24), alturas y ocupación (0-15).
    `estado`: vector en [-1, 1]. Los personajes fuera de la pantalla van a cero.
    """

    necesita_imagen = False

    def __init__(self) -> None:
        self._cruda = np.zeros((24, 24), np.uint8)
        # día, momento, obsequium, planta, bonus, x/y/altura, orientación, objetos de los dos
        tam = 1 + 7 + 1 + 3 + 16 + 3 + 4 + 8 + 8 + (NUM_PERSONAJES - 1) * 7
        self.espacio = spaces.Dict(
            {
                "rejilla": spaces.Box(0, 15, (2, 24, 24), np.uint8),
                "estado": spaces.Box(-1.0, 1.0, (tam,), np.float32),
            }
        )

    def observa(self, estado: dict[str, Any], personajes: np.ndarray) -> dict[str, np.ndarray]:
        _motor.rejilla(self._cruda)
        filas = personajes.tolist()
        _, gx, gy, ga, go, gobj = filas[GUILLERMO]
        v = [min(estado["dia"], 7) / 7]
        v += _uno_de(estado["momento"], 7)
        v.append(estado["obsequium"] / 31)
        v += _uno_de(estado["planta"], 3)
        v += _bits(estado["bonus"], 16)
        v += [gx / 255, gy / 255, ga / 255]
        v += _uno_de(go, 4)
        v += _bits(gobj, 8) + _bits(filas[ADSO][5], 8)
        for visible, x, y, _altura, orientacion, _objetos in filas[1:]:
            if visible:
                v += [1.0, (x - gx) / 24, (y - gy) / 24, *_uno_de(orientacion, 4)]
            else:
                v += [0.0] * 7
        return {
            "rejilla": np.stack((self._cruda & 0x0F, self._cruda >> 4)),
            "estado": np.clip(np.asarray(v, np.float32), -1.0, 1.0),
        }


class ObservadorImagen:
    """La pantalla del juego en grises, a la mitad de tamaño: (1, 100, 160)."""

    necesita_imagen = True

    def __init__(self) -> None:
        self._rgb = np.zeros((200, 320, 3), np.uint8)
        self.espacio = spaces.Box(0, 255, (1, 100, 160), np.uint8)

    def observa(self, estado: dict[str, Any], personajes: np.ndarray) -> np.ndarray:
        _motor.imagen(self._rgb)
        g = self._rgb.astype(np.uint16) @ np.array([77, 150, 29], np.uint16) >> 8
        return (g[::2, ::2] + g[1::2, ::2] + g[::2, 1::2] + g[1::2, 1::2] >> 2).astype(np.uint8)[None]
