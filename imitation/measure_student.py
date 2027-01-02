"""Full games, from the beginning, played by the student alone. The wins are saved in models/wins.

uv run imitation/measure_student.py models/guide/5.pt --games 180
"""

import argparse
import collections
import functools
import json
import multiprocessing as mp
from pathlib import Path

import game
import numpy as np
import student
import torch

WINS = Path("models/wins")
NET = None


def _open(path: str) -> None:
    global NET
    game.open_game()
    NET = student.load(path)


def _game(path: str, temperature: float, seed: int) -> tuple:
    torch.manual_seed(seed)
    obs, i = game.E.reset(seed=seed)
    moves = []
    arrivals = {}  # at each hour, with how much obsequium
    done = False
    while not (done or i["expelled"]):
        moves.append(student.choose(NET, obs, temperature))
        obs, _, te, co, i = game.E.step(moves[-1])
        done = te or co
        arrivals.setdefault((i["day"], i["hour"]), int(i["obsequium"]))
    if i["completed"]:
        data = dict(net=path, seed=seed, temperature=temperature, actions=moves)
        (WINS / f"{Path(path).stem}-{seed}.json").write_text(json.dumps(data))
    return (
        bool(i["completed"]),
        (i["day"], i["hour"]),
        int(i["last_phrase"]),
        (int(i["bonus"]) & 0xFFFF).bit_count(),
        arrivals,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("net", help=".pt network")
    p.add_argument("--games", type=int, default=54)
    p.add_argument("--seed", type=int, default=50_000)
    p.add_argument("--temperature", type=float, default=0.3)
    args = p.parse_args()
    WINS.mkdir(parents=True, exist_ok=True)
    seeds = range(args.seed, args.seed + args.games)
    with mp.Pool(game.PROCESSES, _open, (args.net,)) as pool:
        games = pool.map(functools.partial(_game, args.net, args.temperature), seeds, chunksize=1)
    print(f"{args.net}: wins {sum(r[0] for r in games)} of {args.games}", end="")
    print(f", with {np.mean([r[3] for r in games]):.1f} clues on average")
    print("the others end at (day.hour, last phrase):")
    for ((day, hour), phrase), n in collections.Counter(r[1:3] for r in games if not r[0]).most_common():
        print(f"  {day}.{hour} {phrase}: {n}")
    print("how many reach each hour (median obsequium):")
    for m in sorted({m for r in games for m in r[4]}):
        obsequium = [r[4][m] for r in games if m in r[4]]
        print(f"  {m[0]}.{m[1]}: {len(obsequium)} ({np.median(obsequium):.0f})")
