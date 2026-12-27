"""Pasos por segundo del entorno, sin red neuronal: python ejemplos/velocidad.py --procesos 4"""

import argparse
import multiprocessing as mp
import time

import numpy as np

from abadia_rl import AbadiaEnv


def juega(args: tuple[int, int]) -> tuple[float, int]:
    semilla, pasos = args
    env = AbadiaEnv()
    env.reset(seed=semilla)
    acciones = np.random.default_rng(semilla).integers(env.action_space.n, size=pasos).tolist()
    episodios, t = 0, time.perf_counter()
    for a in acciones:
        if env.step(a)[2]:
            episodios += 1
            env.reset()
    return pasos / (time.perf_counter() - t), episodios


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--procesos", type=int, default=1)
    p.add_argument("--pasos", type=int, default=100_000)
    a = p.parse_args()
    with mp.get_context("spawn").Pool(a.procesos) as pool:
        r = pool.map(juega, [(i, a.pasos) for i in range(a.procesos)], chunksize=1)
    print(f"{sum(v for v, _ in r):,.0f} pasos/s en total, {sum(e for _, e in r)} partidas terminadas")
