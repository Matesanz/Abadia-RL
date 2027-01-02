"""Interchangeable observations: each observer defines its space and how it is filled."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from gymnasium import spaces

from . import _engine

GUILLERMO, ADSO = 0, 1
NUM_CHARACTERS = 8
NUM_OBJECTS = 8
NUM_PHRASES = 56  # index 56 is the engine's empty phrase: none
ROOM_SIDE = 24
BLOCKED = 2
SIGHT_RANGE = 40  # the furthest, in cells, that something can be seen

# Layout of the `state` vector of VisibleObserver, with the index where each block starts:
#   0 Guillermo: x, y, height       31 obsequium
#   3 his orientation (4)           32 floor (3)
#   7 his objects (8)               35 whether the camera follows Guillermo
#  15 Adso's objects (8)            36 last phrase, or none (57)
#  23 day                           93 numeral on the parchment, if read (3)
#  24 hour of the day (7)           96 the other 7 characters: visible, x, y, orientation (4)
#                                  145 the 8 objects: visible on the ground, x, y
#                                  169 with `clock`, how long the current hour has lasted
STATE_SIZE = 169
CLOCK_SCALE = 1000  # steps that make up a 1 on the clock. Nones lasts 640

# Front-right cell of the body relative to (x, y), for each orientation.
_FRONT_RIGHT = ((0, 0), (0, -1), (-1, -1), (-1, 0))

# Tables to translate the engine's grid in one go: 4 bits of height and 4 of occupancy.
_step_height = (np.arange(256) & 0x0F) - np.arange(-255, 256)[:, None]
_RELATIVE = np.where(np.abs(_step_height) <= 1, _step_height, BLOCKED).astype(np.int8)
_OCCUPIED = (np.arange(256) >> 4 & 3).astype(np.int8)


class Observer(Protocol):
    space: spaces.Space
    needs_image: bool

    def observe(self, state: dict[str, Any], characters: np.ndarray) -> Any: ...


def _bits(value: int, n: int) -> list[float]:
    return [float(value >> i & 1) for i in range(n)]


class VisibleObserver:
    """What a player sees on the screen and the scoreboard, and nothing else.

    `cells`: two layers of integers.
      - Ground relative to Guillermo: -1 one step down, 0 level, 1 one step up, 2 blocked.
      - Who is on it: 0 nobody, 1 a character, 2 Adso, 3 Guillermo (only with the whole room).
    `state`: 169 numbers in [-1, 1]. Anything not on the screen is zero.

    With `window=n` (odd) the cells are an n×n square centered on Guillermo and rotated
    so that he always faces up; the positions and orientations of the others are rotated
    the same way. With `window=None` it is the whole room, 24×24 and not rotated.

    With `clock` it adds how many steps the current hour has lasted. It is not on the screen, but a player senses it,
    and without it the network, which has no memory, cannot tell whether the hour has just begun or is about to end.
    """

    needs_image = False

    def __init__(self, window: int | None = 15, clock: bool = False) -> None:
        if window is not None and (window < 1 or window % 2 == 0):
            raise ValueError("window must be a positive odd number, or None for the whole room")
        self.window, self.clock = window, clock
        self._raw = np.zeros((ROOM_SIDE, ROOM_SIDE), np.uint8)
        self._objects = np.zeros((NUM_OBJECTS, 3), np.int32)
        side = window or ROOM_SIDE
        self.space = spaces.Dict(
            {
                "cells": spaces.Box(-1, 3, (2, side, side), np.int8),
                "state": spaces.Box(-1.0, 1.0, (STATE_SIZE + clock,), np.float32),
            }
        )

    def observe(self, state: dict[str, Any], characters: np.ndarray) -> dict[str, np.ndarray]:
        rows = characters.tolist()
        return {
            "cells": self._cells(state, rows[GUILLERMO]),
            "state": self._vector(state, rows),
        }

    def _cells(self, state: dict[str, Any], guillermo: list[int]) -> np.ndarray:
        _, gx, gy, height, orientation, _ = guillermo
        n = self.window
        side = n or ROOM_SIDE
        layers = np.zeros((2, side, side), np.int8)
        layers[0] = BLOCKED
        x, y = gx - state["grid_x"], gy - state["grid_y"]
        # If the camera follows someone else, Guillermo may not be in the visible room.
        in_room = 0 < x < ROOM_SIDE and 0 < y < ROOM_SIDE and state["guillermo_on_floor"]
        if state["in_dark"] or (n is not None and not in_room):
            return layers

        _engine.grid(self._raw)
        ground = _RELATIVE[height - state["grid_height"] + 255][self._raw]
        occupied = _OCCUPIED[self._raw]
        if in_room:
            # He takes up 4 cells on level ground and 1 on stairs.
            width = 0 if state["on_stairs"] else 1
            occupied[y - width : y + 1, x - width : x + 1] = 3 if n is None else 0
        if n is None:
            layers[0], layers[1] = ground, occupied
            return layers

        if not state["on_stairs"]:
            # Center: of his 4 cells, the front-right one. That way the body always falls in the same place.
            dx, dy = _FRONT_RIGHT[orientation]
            x, y = x + dx, y + dy
        # Copy the part of the window that falls inside the room; the rest stays blocked.
        x0, y0 = x - n // 2, y - n // 2
        xa, xb, ya, yb = max(x0, 0), min(x0 + n, ROOM_SIDE), max(y0, 0), min(y0 + n, ROOM_SIDE)
        layers[0, ya - y0 : yb - y0, xa - x0 : xb - x0] = ground[ya:yb, xa:xb]
        layers[1, ya - y0 : yb - y0, xa - x0 : xb - x0] = occupied[ya:yb, xa:xb]
        # Facing -y (1) is already up. From there, a quarter turn per orientation.
        if orientation == 0:  # +x
            layers = layers.transpose(0, 2, 1)[:, ::-1]
        elif orientation == 2:  # -x
            layers = layers.transpose(0, 2, 1)[:, :, ::-1]
        elif orientation == 3:  # +y
            layers = layers[:, ::-1, ::-1]
        return np.ascontiguousarray(layers)

    def _vector(self, state: dict[str, Any], rows: list[list[int]]) -> np.ndarray:
        _, gx, gy, height, orientation, objects = rows[GUILLERMO]
        rotated = self.window is not None

        def relative(x: int, y: int) -> tuple[float, float]:
            """(right, down) in the same system as the cells, as a fraction of the screen."""
            dx, dy = x - gx, y - gy
            if rotated:
                dx, dy = ((dy, -dx), (dx, dy), (-dy, dx), (-dx, -dy))[orientation]
            return dx / SIGHT_RANGE, dy / SIGHT_RANGE

        # Almost everything is zero: only the other values are written.
        v = np.zeros(STATE_SIZE + self.clock, np.float32)
        if self.clock:
            v[STATE_SIZE] = state["hour_steps"] / CLOCK_SCALE
        v[0:3] = gx / 255, gy / 255, height / 255
        v[3 + orientation] = 1
        v[7:15] = _bits(objects, 8)
        v[15:23] = _bits(rows[ADSO][5], 8)
        v[23] = min(state["day"], 7) / 7
        v[24 + state["hour"]] = 1
        v[31] = state["obsequium"] / 31
        v[32 + state["floor"]] = 1
        v[35] = state["camera"] == 0
        v[36 + state["last_phrase"]] = 1
        if state["numeral_read"]:
            v[92 + state["numeral_read"]] = 1
        if not state["in_dark"]:
            for i, (visible, x, y, _height, ori, _objects) in enumerate(rows[1:]):
                if visible:
                    p = 96 + 7 * i
                    v[p : p + 3] = 1, *relative(x, y)
                    v[p + 3 + ((ori - orientation) % 4 if rotated else ori)] = 1
            _engine.objects(self._objects)
            for i, (visible, x, y) in enumerate(self._objects.tolist()):
                if visible:
                    p = 145 + 3 * i
                    v[p : p + 3] = 1, *relative(x, y)
        return np.clip(v, -1.0, 1.0, out=v)


class ImageObserver:
    """The game screen in grayscale, at half size: (1, 100, 160)."""

    needs_image = True

    def __init__(self) -> None:
        self._rgb = np.zeros((200, 320, 3), np.uint8)
        self.space = spaces.Box(0, 255, (1, 100, 160), np.uint8)

    def observe(self, state: dict[str, Any], characters: np.ndarray) -> np.ndarray:
        _engine.image(self._rgb)
        g = self._rgb.astype(np.uint16) @ np.array([77, 150, 29], np.uint16) >> 8
        return (g[::2, ::2] + g[1::2, ::2] + g[::2, 1::2] + g[1::2, 1::2] >> 2).astype(np.uint8)[None]
