"""Repite las jugadas de partidas ganadas y mira si el juego vuelve a dar la investigación por completada.

uv run imitacion/repite_ganadas.py modelos/ganadas/*.json
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import juego


def _repite(fichero: str) -> bool:
    d = json.loads(Path(fichero).read_text())
    _, i = juego.E.reset(seed=d["semilla"])
    for a in d["acciones"]:
        *_, te, co, i = juego.E.step(a)
        if te or co:
            break
    return bool(i["completado"])


if __name__ == "__main__":
    with mp.Pool(juego.PROCESOS, juego.abre) as p:
        bien = p.map(_repite, sys.argv[1:], chunksize=1)
    print("completadas", sum(bien), "de", len(bien))
    for f, b in zip(sys.argv[1:], bien):
        if not b:
            print("  no:", f)
