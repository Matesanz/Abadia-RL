"""Shortest routes across the whole abbey, with the engine's own walking rules (Personaje.cpp and RejillaPantalla.cpp)."""

import collections
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

HINTS = Path(__file__).parent / "hints"
ROUTES = json.loads((HINTS / "routes.json").read_text())
STUCK = {tuple(p) for p in ROUTES["stuck"]}  # (x, y, height, orientation): pushing there does not get through
AHEAD = [(1, 0), (0, -1), (-1, 0), (0, 1)]  # where each orientation advances to
TABLE = [(0, 1, -1, 0, 1, -2, 2, -1), (1, 0, 0, 1, -2, -2, -1, -2), (0, -1, 1, 0, -2, 1, -2, 1), (-1, 0, 0, -1, 1, 1, 1, 2)]
CLOSED = 99  # height of what is unknown: no way through

Pose = tuple[int, int, int, bool, bool, int]


class AbbeyMap(dict):
    """(floor, x, y) -> height. Remembers where each pose leads, and forgets it if a cell changes."""

    def __init__(self, *a) -> None:
        super().__init__(*a)
        self.seen = {}

    def pop(self, k):
        self.seen.clear()
        return super().pop(k)

    def __setitem__(self, k, v) -> None:
        if self.get(k) != v:
            self.seen.clear()
            super().__setitem__(k, v)


def read_map() -> AbbeyMap:
    return AbbeyMap({(p, x, y): h for p, x, y, h in np.load(HINTS / "map.npz")["cells"].tolist()})


def floor(height: int) -> int:
    return 0 if height < 0xD else 22 if height >= 0x18 else 11


def advance(ground: dict, q: Pose) -> Pose | None:
    """Where advancing from that pose ends, or None if it is not possible."""
    x, y, h, on_stairs, turned, o = q
    if not on_stairs and (x, y, h, o) in STUCK:
        return None
    base = floor(h)
    t = TABLE[o]
    d = 6 if on_stairs else 4
    px, py = x + t[d], y + t[d + 1]

    def rise(j, i):
        return ground.get((base, px + j * t[2] + i * t[0], py + j * t[3] + i * t[1]), CLOSED) - (h - base)

    ax, ay = AHEAD[o]
    reversed_axis = o in (1, 2)
    if not on_stairs:
        a, b = rise(0, 1), rise(0, 2)
        a = a if a == b else 2
        if a == 0:
            return x + ax, y + ay, h, on_stairs, turned, o
        if a not in (1, -1):
            return None
        n = 2 if reversed_axis else 1
        return x + ax * n, y + ay * n, h + a, True, turned, o
    a, b = rise(1, 1), rise(0, 1)
    if not turned:
        if a not in (1, -1):
            return None
        if a == b:
            n = 1 if reversed_axis else 2
            return x + ax * n, y + ay * n, h + a, False, turned, o
        return x + ax, y + ay, h + a, True, turned, o
    return (x + ax, y + ay, h, on_stairs, turned, o) if (b if reversed_axis else a) == 0 else None


def turn(q: Pose, direction: int) -> Pose:
    x, y, h, on_stairs, turned, o = q
    return x, y, h, on_stairs, (not turned) if on_stairs else turned, (o + direction) & 3


def route(
    ground: dict, q: Pose, goal: Callable, forbidden: Callable | None = None, limit: float = float("inf")
) -> list[int] | None:
    """Moves to a pose that satisfies `goal` without stepping on those that satisfy `forbidden`, or None if there is no route."""
    came_from = {q: None}
    queue = collections.deque([q])
    seen = ground.seen if isinstance(ground, AbbeyMap) else {}
    while queue:
        z = queue.popleft()
        if goal(z):
            moves = []
            while came_from[z]:
                z, a = came_from[z]
                moves.append(a)
            return moves[::-1]
        if len(came_from) > limit:
            break
        exits = seen.get(z)
        if exits is None:
            n = advance(ground, z)
            exits = seen[z] = (((1, n),) if n else ()) + ((2, turn(z, 1)), (3, turn(z, -1)))
        for a, n in exits:
            if n not in came_from and not (forbidden and forbidden(n)):
                came_from[n] = (z, a)
                queue.append(n)
    return None
