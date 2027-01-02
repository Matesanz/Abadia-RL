"""Steps per second of the environment, without a neural network: python examples/speed.py --processes 4"""

import argparse
import multiprocessing as mp
import time

import numpy as np

from abadia_rl import AbadiaEnv


def play(args: tuple[int, int]) -> tuple[float, int]:
    seed, steps = args
    env = AbadiaEnv()
    env.reset(seed=seed)
    actions = np.random.default_rng(seed).integers(env.action_space.n, size=steps).tolist()
    episodes, t = 0, time.perf_counter()
    for a in actions:
        if env.step(a)[2]:
            episodes += 1
            env.reset()
    return steps / (time.perf_counter() - t), episodes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--steps", type=int, default=100_000)
    a = p.parse_args()
    with mp.get_context("spawn").Pool(a.processes) as pool:
        r = pool.map(play, [(i, a.steps) for i in range(a.processes)], chunksize=1)
    print(f"{sum(v for v, _ in r):,.0f} steps/s in total, {sum(e for _, e in r)} games finished")
