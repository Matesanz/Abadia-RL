"""Why the vespers mass of the first day is missed, game by game.

    uv run examples/why_mass.py models/pc1-s2/final.zip

The mass counts if Guillermo is on his exact cell and facing the altar once the abbot and the monks
have arrived. Then the abbot says «Oremos», and he must not move until the phrase ends.
"""

import argparse
import collections
import functools

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from train_curiosity import MASS_PHRASE, MAX_STEPS, make_game, sees_clock

from abadia_rl.parallel import ParallelGames

PLACE, FACING = (0x84, 0x4B), 1
VESPERS = 5
YOU_ARE_LATE, TAKE_YOUR_PLACE = 6, 45
# Where Guillermo is, according to the game.
OUTSIDE, IN_CHURCH, WRONG_FACING, IN_PLACE = range(4)
FIELDS = ("day", "hour", "expelled", "where", "oremus", "late", "take_place")

CAUSES = (
    "completes the mass",
    "hears «Oremos», but moves before it ends",
    "takes his place, but leaves before «Oremos»",
    "still in place when the game ends",
    "steps on his cell, but not facing the altar",
    "enters the church, but never steps on his cell",
    "does not enter the church",
    "does not reach vespers",
)


class WatchMass(gym.Wrapper):
    """Add to `info`, as numbers, what decides whether the mass counts."""

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        dx, dy = info["x"] ^ PLACE[0], info["y"] ^ PLACE[1]
        if info["height"] >= 0x0B or (dx | dy) >= 0x10:  # the same calculation as the game
            info["where"] = OUTSIDE
        elif dx | dy:
            info["where"] = IN_CHURCH
        else:
            info["where"] = IN_PLACE if info["orientation"] == FACING else WRONG_FACING
        info["oremus"] = MASS_PHRASE in info["phrases"]
        info["late"] = YOU_ARE_LATE in info["phrases"]
        info["take_place"] = TAKE_YOUR_PLACE in info["phrases"]
        return obs, r, terminated, truncated, info


class Game:
    def __init__(self) -> None:
        self.steps = self.entered = self.longest = self.streak = self.waited = self.late = self.take_place = 0
        self.farthest, self.where, self.oremus = OUTSIDE, OUTSIDE, None
        self.vespers = self.completed = False

    def record(self, i: dict) -> None:
        if i["day"] > 1 or i["hour"] > VESPERS:
            # When he is expelled the game also moves to the next hour: that is not completing the mass.
            self.completed |= self.vespers and not i["expelled"]
            return
        if i["hour"] < VESPERS or i["expelled"]:
            return
        self.vespers = True
        self.steps += 1
        self.where = i["where"]
        self.farthest = max(self.farthest, self.where)
        if self.where != OUTSIDE and not self.entered:
            self.entered = self.steps
        self.streak = self.streak + 1 if self.where == IN_PLACE else 0
        self.longest = max(self.longest, self.streak)
        self.late += i["late"]
        self.take_place += i["take_place"]
        if i["oremus"]:
            self.oremus, self.waited = self.steps, self.streak

    def cause(self) -> int:
        if self.completed:
            return 0
        if self.oremus:
            return 1
        if self.farthest == IN_PLACE:
            return 3 if self.where == IN_PLACE else 2
        return {WRONG_FACING: 4, IN_CHURCH: 5}.get(self.farthest, 6 if self.vespers else 7)


def make(clock: bool) -> gym.Env:
    return WatchMass(make_game(clock))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model")
    p.add_argument("--games", type=int, default=60)
    p.add_argument("--seed", type=int, default=50_000)
    a = p.parse_args()
    torch.manual_seed(1)
    torch.set_num_threads(1)
    net = PPO.load(a.model, device="cpu")
    env = ParallelGames([functools.partial(make, sees_clock(net))] * a.games, FIELDS)
    env.seed(a.seed)
    obs = env.reset()
    games, alive = [Game() for _ in range(a.games)], set(range(a.games))
    for _ in range(MAX_STEPS):
        obs, _, ends, infos = env.step(net.predict(obs)[0])
        for k in list(alive):
            games[k].record(infos[k])
            if ends[k]:
                alive.discard(k)
        if not alive:
            break
    env.close()

    groups = collections.defaultdict(list)
    for x in games:
        groups[x.cause()].append(x)
    for cause, text in enumerate(CAUSES):
        if cause in groups:
            print(f"{len(groups[cause]):>3}  {text}")

    def median_of(values) -> str:
        values = list(values)
        return f"{np.median(values):.0f} (from {min(values)} to {max(values)})" if values else "-"

    print("\nMedian, in steps (each step is 2 frames):")
    print("  from the start of vespers to entering the church:", median_of(x.entered for x in games if x.entered))
    print("  longest time in place:", median_of(x.longest for x in games if x.longest))
    print("  from the start of vespers to «Oremos»:", median_of(x.oremus for x in games if x.oremus))
    print("  time already in place when «Oremos» is heard:", median_of(x.waited for x in games if x.oremus))
    print(
        f"Warnings from the abbot, in total: «Llegáis tarde» (you are late) {sum(x.late for x in games)},"
        f" «Ocupad vuestro sitio» (take your place) {sum(x.take_place for x in games)}"
    )


if __name__ == "__main__":
    main()
