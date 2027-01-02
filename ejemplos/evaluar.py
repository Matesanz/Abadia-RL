"""Hasta dónde llega cada modelo: uv run ejemplos/evaluar.py modelos/prueba/final.zip"""

import argparse
import collections
import functools
from pathlib import Path

import numpy as np
import torch
from entrenar_curiosidad import CAMPOS, crea_partida, ve_el_reloj
from stable_baselines3 import PPO

from abadia_rl.paralelo import PartidasParalelas

MOMENTOS = ("noche", "prima", "tercia", "sexta", "nona", "vísperas", "completas")
VISPERAS = 5
SITIO_IGLESIA = (0x84, 0x4B)  # donde tiene que ponerse Guillermo en misa, en la planta baja


def evalua(modelo: str | Path, partidas: int = 20, semilla: int = 50_000) -> str:
    """Juega `partidas` y resume en una línea hasta dónde llegan."""
    torch.manual_seed(1)
    red = PPO.load(modelo, device="cpu")
    env = PartidasParalelas([functools.partial(crea_partida, ve_el_reloj(red))] * partidas, CAMPOS)
    env.seed(semilla)
    obs = env.reset()
    lejos, en_sitio, finales = [(1, 0)] * partidas, set(), {}  # cerca del sitio, aunque no sea la casilla exacta
    while len(finales) < partidas:
        obs, _, fines, infos = env.step(red.predict(obs)[0])
        for k in set(range(partidas)) - finales.keys():
            i = infos[k]
            if not i["expulsado"]:  # al expulsarlo el juego avanza el momento, y no cuenta
                lejos[k] = max(lejos[k], (i["dia"], i["momento"]))
                distancia = max(abs(i["x"] - SITIO_IGLESIA[0]), abs(i["y"] - SITIO_IGLESIA[1]))
                if i["momento"] == VISPERAS and i["altura"] < 13 and distancia <= 2:
                    en_sitio.add(k)
            if fines[k]:
                finales[k] = i
    env.close()
    momentos = ", ".join(
        f"{n} hasta día {dia} {MOMENTOS[momento]}" for (dia, momento), n in sorted(collections.Counter(lejos).items())
    )
    misas = sum(i["misa"] for i in finales.values())
    salas = np.mean([i["pantallas_visitadas"] for i in finales.values()])
    return (
        f"de {partidas} partidas: {momentos} | a 2 casillas o menos de su sitio en la iglesia {len(en_sitio)}"
        f" | oyen «Oremos» {misas} | {salas:.1f} salas"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modelos", nargs="+")
    p.add_argument("--partidas", type=int, default=20)
    p.add_argument("--semilla", type=int, default=50_000)
    a = p.parse_args()
    torch.set_num_threads(1)
    for modelo in a.modelos:
        print(f"{modelo}: {evalua(modelo, a.partidas, a.semilla)}", flush=True)


if __name__ == "__main__":
    main()
