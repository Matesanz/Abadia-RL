"""Measure on this computer how many games at once work best and whether the GPU helps.

    uv run examples/benchmark_training.py

It really trains for a few seconds with each combination and reports where the time goes.
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import torch
from train_curiosity import KeepGoodGames, make_training

ROLLOUT = 8192


def time_method(obj, name: str, times: dict[str, float], key: str) -> None:
    original = getattr(obj, name)

    def timed(*args, **kw):
        t = time.perf_counter()
        try:
            return original(*args, **kw)
        finally:
            times[key] += time.perf_counter() - t

    setattr(obj, name, timed)


def measure(games: int, device: str, threads: int, rollouts: int) -> tuple[float, dict[str, float]]:
    torch.set_num_threads(threads)
    env, model = make_training(games, 0, device, ROLLOUT)
    try:
        model.learn(ROLLOUT, callback=KeepGoodGames())  # warm-up: starting the games and the GPU does not count
        times = dict.fromkeys(("play", "decide", "learn"), 0.0)
        time_method(env, "step", times, "play")
        time_method(model.policy, "forward", times, "decide")
        time_method(model, "train", times, "learn")
        t = time.perf_counter()
        model.learn(ROLLOUT * rollouts, reset_num_timesteps=False, callback=KeepGoodGames())
        total = time.perf_counter() - t
    finally:
        env.close()
    return ROLLOUT * rollouts / total, {c: v / total for c, v in times.items()}


def main() -> None:
    cores = len(os.sched_getaffinity(0))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--games", type=int, nargs="+", help="defaults depend on the number of cores")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4], help="torch threads to try on the CPU")
    p.add_argument("--rollouts", type=int, default=8, help="rollouts of 8,192 steps per combination")
    a = p.parse_args()
    games = a.games or [n for n in (8, 16, 32, 64, 128, 256) if n <= 8 * cores]
    cases = [("cpu", h) for h in a.threads if h <= cores]
    print(f"{platform.processor() or platform.machine()}, {cores} CPU threads, torch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        cases.append(("cuda", 1))
    else:
        print("Torch finds no GPU: only the CPU is measured")

    print(f"\n{'device':<12}{'threads':>8}{'games':>10}{'steps/s':>10}{'play':>8}{'decide':>9}{'learn':>10}{'other':>7}")
    results = []
    for device, threads in cases:
        for n in games:
            rate, split = measure(n, device, threads, a.rollouts)
            results.append((rate, device, threads, n))
            print(
                f"{device:<12}{threads:>8}{n:>10}{rate:>10,.0f}{split['play']:>8.0%}{split['decide']:>9.0%}"
                f"{split['learn']:>10.0%}{1 - sum(split.values()):>7.0%}", flush=True,
            )
    rate, device, threads, n = max(results)
    print(
        f"\nFastest: 10 million steps in about {1e7 / rate / 60:.0f} minutes with\n"
        f"  uv run examples/train_curiosity.py --name test --games {n} --device {device} --threads {threads}"
    )


if __name__ == "__main__":
    main()
