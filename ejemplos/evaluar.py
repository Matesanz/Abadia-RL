"""Hasta dónde llega un modelo: uv run ejemplos/evaluar.py modelos/prueba/final.zip"""

import argparse
import collections

import numpy as np
import torch
from entrenar_curiosidad import CAMPOS, crea_partida
from stable_baselines3 import PPO

from abadia_rl.paralelo import PartidasParalelas

MOMENTOS = ("noche", "prima", "tercia", "sexta", "nona", "vísperas", "completas")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modelo")
    p.add_argument("--partidas", type=int, default=20)
    p.add_argument("--semilla", type=int, default=50_000)
    a = p.parse_args()

    torch.manual_seed(1)
    torch.set_num_threads(1)
    modelo = PPO.load(a.modelo, device="cpu")
    env = PartidasParalelas([crea_partida] * a.partidas, CAMPOS)
    env.seed(a.semilla)
    obs = env.reset()
    lejos, finales = [(1, 0)] * a.partidas, {}
    while len(finales) < a.partidas:
        obs, _, fines, infos = env.step(modelo.predict(obs)[0])
        for k in set(range(a.partidas)) - finales.keys():
            if not infos[k]["expulsado"]:  # al expulsarlo el juego avanza el momento, y no cuenta
                lejos[k] = max(lejos[k], (infos[k]["dia"], infos[k]["momento"]))
            if fines[k]:
                finales[k] = infos[k]
    env.close()

    for (dia, momento), n in sorted(collections.Counter(lejos).items()):
        print(f"{n:>3} partidas llegan hasta: día {dia}, {MOMENTOS[momento]}")
    for nombre, campo in (("misas empezadas", "misa"), ("salas", "pantallas_visitadas"), ("obsequium", "obsequium")):
        print(f"{nombre}: {np.mean([i[campo] for i in finales.values()]):.2f} de media")


if __name__ == "__main__":
    main()
