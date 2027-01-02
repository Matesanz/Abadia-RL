"""La partida de este proceso (el motor solo admite una) y cómo leer en ella la postura de Guillermo y el suelo."""

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ejemplos"))
from entrenar_curiosidad import crea_partida  # noqa: E402

from abadia_rl import _motor  # noqa: E402

PROCESOS = int(os.environ.get("PROCESOS", max(1, (os.cpu_count() or 2) - 2)))
E = None  # la partida, cuando el proceso ya ha llamado a abre()


def abre() -> None:
    global E
    torch.set_num_threads(1)
    E = crea_partida(reloj=True)  # con reloj; las redes que no lo ven lo recortan (alumna.ve)


def postura(i: dict) -> tuple:
    """(x, y, altura, en desnivel, girado en el desnivel, orientación), lo que usa mapa.py."""
    if not i["en_desnivel"]:
        return i["x"], i["y"], i["altura"], False, False, i["orientacion"]
    lineas = [linea for linea in E.unwrapped.guarda().split("\n") if "esnivel" in linea][:2]
    en, girado = (int(linea.split("/")[0]) > 0 for linea in lineas)
    return i["x"], i["y"], i["altura"], en, girado, i["orientacion"]


def aprende(suelo: dict) -> None:
    """Apunta en `suelo` las alturas de la pantalla en la que está Guillermo."""
    e = E.unwrapped._estado
    rejilla = np.zeros((24, 24), np.uint8)
    _motor.rejilla(rejilla)
    for j in range(24):
        for k in range(24):
            casilla = e["rejilla_altura"], e["rejilla_x"] + k, e["rejilla_y"] + j
            centro = 4 <= j < 20 and 4 <= k < 20
            if rejilla[j, k] < 16 and (centro or casilla not in suelo):
                suelo[casilla] = int(rejilla[j, k])
