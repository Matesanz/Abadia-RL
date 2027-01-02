"""Replay the moves of won games and check that the game again declares the investigation complete.

uv run imitation/replay_wins.py models/wins/*.json
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import game


def _replay(file: str) -> bool:
    d = json.loads(Path(file).read_text())
    _, i = game.E.reset(seed=d["seed"])
    for a in d["actions"]:
        *_, te, co, i = game.E.step(a)
        if te or co:
            break
    return bool(i["completed"])


if __name__ == "__main__":
    with mp.Pool(game.PROCESSES, game.open_game) as p:
        correct = p.map(_replay, sys.argv[1:], chunksize=1)
    print("completed", sum(correct), "out of", len(correct))
    for f, b in zip(sys.argv[1:], correct):
        if not b:
            print("  no:", f)
