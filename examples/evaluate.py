"""How far each model gets: uv run examples/evaluate.py models/test/final.zip"""

import argparse
import collections
import functools
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from train_curiosity import FIELDS, make_game, sees_clock

from abadia_rl.parallel import ParallelGames

HOURS = ("night", "prime", "terce", "sext", "nones", "vespers", "compline")
VESPERS = 5
CHURCH_PLACE = (0x84, 0x4B)  # where Guillermo must stand during mass, on the ground floor


def evaluate(model: str | Path, games: int = 20, seed: int = 50_000) -> str:
    """Play `games` games and sum up in one line how far they get."""
    torch.manual_seed(1)
    net = PPO.load(model, device="cpu")
    env = ParallelGames([functools.partial(make_game, sees_clock(net))] * games, FIELDS)
    env.seed(seed)
    obs = env.reset()
    farthest, at_place, finals = [(1, 0)] * games, set(), {}  # close to the place, even if not on the exact cell
    while len(finals) < games:
        obs, _, ends, infos = env.step(net.predict(obs)[0])
        for k in set(range(games)) - finals.keys():
            i = infos[k]
            if not i["expelled"]:  # when he is expelled the game moves to the next hour, which does not count
                farthest[k] = max(farthest[k], (i["day"], i["hour"]))
                distance = max(abs(i["x"] - CHURCH_PLACE[0]), abs(i["y"] - CHURCH_PLACE[1]))
                if i["hour"] == VESPERS and i["height"] < 13 and distance <= 2:
                    at_place.add(k)
            if ends[k]:
                finals[k] = i
    env.close()
    hours = ", ".join(
        f"{n} up to day {day} {HOURS[hour]}" for (day, hour), n in sorted(collections.Counter(farthest).items())
    )
    masses = sum(i["mass"] for i in finals.values())
    rooms = np.mean([i["screens_visited"] for i in finals.values()])
    return (
        f"of {games} games: {hours} | within 2 cells of his place in church {len(at_place)}"
        f" | hear «Oremos» {masses} | {rooms:.1f} rooms"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--seed", type=int, default=50_000)
    a = p.parse_args()
    torch.set_num_threads(1)
    for model in a.models:
        print(f"{model}: {evaluate(model, a.games, a.seed)}", flush=True)


if __name__ == "__main__":
    main()
