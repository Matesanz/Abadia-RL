"""Partidas enteras, desde el principio, jugadas solo por la alumna. Las ganadas se guardan en modelos/ganadas.

uv run imitacion/mide_alumna.py modelos/guia/5.pt --partidas 180
"""

import argparse
import collections
import functools
import json
import multiprocessing as mp
from pathlib import Path

import alumna
import juego
import numpy as np
import torch

GANADAS = Path("modelos/ganadas")
RED = None


def _abre(ruta: str) -> None:
    global RED
    juego.abre()
    RED = alumna.carga(ruta)


def _partida(ruta: str, temperatura: float, semilla: int) -> tuple:
    torch.manual_seed(semilla)
    obs, i = juego.E.reset(seed=semilla)
    jugadas = []
    llega = {}  # a cada momento, con cuánto obsequium
    fin = False
    while not (fin or i["expulsado"]):
        jugadas.append(alumna.elige(RED, obs, temperatura))
        obs, _, te, co, i = juego.E.step(jugadas[-1])
        fin = te or co
        llega.setdefault((i["dia"], i["momento"]), int(i["obsequium"]))
    if i["completado"]:
        datos = dict(red=ruta, semilla=semilla, temperatura=temperatura, acciones=jugadas)
        (GANADAS / f"{Path(ruta).stem}-{semilla}.json").write_text(json.dumps(datos))
    return (
        bool(i["completado"]),
        (i["dia"], i["momento"]),
        int(i["ultima_frase"]),
        (int(i["bonus"]) & 0xFFFF).bit_count(),
        llega,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("red", help="red .pt")
    p.add_argument("--partidas", type=int, default=54)
    p.add_argument("--semilla", type=int, default=50_000)
    p.add_argument("--temperatura", type=float, default=0.3)
    args = p.parse_args()
    GANADAS.mkdir(parents=True, exist_ok=True)
    semillas = range(args.semilla, args.semilla + args.partidas)
    with mp.Pool(juego.PROCESOS, _abre, (args.red,)) as pool:
        partidas = pool.map(functools.partial(_partida, args.red, args.temperatura), semillas, chunksize=1)
    print(f"{args.red}: gana {sum(r[0] for r in partidas)} de {args.partidas}", end="")
    print(f", con {np.mean([r[3] for r in partidas]):.1f} pistas de media")
    print("las demás acaban en (día.momento, última frase):")
    for ((dia, hora), frase), n in collections.Counter(r[1:3] for r in partidas if not r[0]).most_common():
        print(f"  {dia}.{hora} {frase}: {n}")
    print("cuántas llegan a cada momento (obsequium mediano):")
    for m in sorted({m for r in partidas for m in r[4]}):
        obsequium = [r[4][m] for r in partidas if m in r[4]]
        print(f"  {m[0]}.{m[1]}: {len(obsequium)} ({np.median(obsequium):.0f})")
