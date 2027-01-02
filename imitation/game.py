"""The game of this process (the engine only allows one) and how to read Guillermo's pose and the ground from it."""

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from train_curiosity import make_game  # noqa: E402

from abadia_rl import _engine  # noqa: E402

PROCESSES = int(os.environ.get("PROCESSES", max(1, (os.cpu_count() or 2) - 2)))
E = None  # the game, once the process has called open_game()


def open_game() -> None:
    global E
    torch.set_num_threads(1)
    E = make_game(clock=True)  # with clock; networks that do not see it drop it (student.choose)


def pose(i: dict) -> tuple:
    """(x, y, height, on stairs, turned on the stairs, orientation), as used by abbey_map.py."""
    if not i["on_stairs"]:
        return i["x"], i["y"], i["height"], False, False, i["orientation"]
    lines = [line for line in E.unwrapped.save().split("\n") if "esnivel" in line][:2]
    on_stairs, turned = (int(line.split("/")[0]) > 0 for line in lines)
    return i["x"], i["y"], i["height"], on_stairs, turned, i["orientation"]


def learn_ground(ground: dict) -> None:
    """Record in `ground` the heights of the screen Guillermo is on."""
    e = E.unwrapped._state
    grid = np.zeros((24, 24), np.uint8)
    _engine.grid(grid)
    for j in range(24):
        for k in range(24):
            cell = e["grid_height"], e["grid_x"] + k, e["grid_y"] + j
            central = 4 <= j < 20 and 4 <= k < 20
            if grid[j, k] < 16 and (central or cell not in ground):
                ground[cell] = int(grid[j, k])
