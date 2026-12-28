"""Qué dice cada frase del juego, resumido en tres variables: tipo, lugar y objeto.

Sale solo del texto que lee el jugador, clasificado a mano. Los números son los del motor.
"""

from __future__ import annotations

import numpy as np

TIPOS = ("info", "aviso", "pregunta", "orden", "prohibicion", "permiso")
# «hablante» es acudir a quien habla; «personaje», que Guillermo se quede donde está;
# «sitio», su puesto en la iglesia o en el refectorio; «fuera», salir del edificio.
LUGARES = (
    "iglesia", "refectorio", "celda", "biblioteca", "scriptorium",
    "sitio", "fuera", "hablante", "personaje",
)  # fmt: skip
OBJETOS = ("manuscrito", "lampara", "libro")

# Las que no están aquí son «info» sin lugar ni objeto.
_CLASES: dict[int, tuple[str, ...]] = {
    1: ("orden", "hablante"),
    3: ("orden",),  # las normas de la abadía: nombra varios lugares, pero no manda ir a ninguno ya
    4: ("orden", "manuscrito"),
    5: ("orden", "manuscrito"),
    6: ("aviso",),
    7: ("info", "celda"),
    8: ("orden", "hablante"),
    9: ("orden", "fuera"),
    10: ("aviso",),
    11: ("orden", "iglesia"),
    12: ("orden", "refectorio"),
    13: ("permiso", "celda"),
    14: ("aviso",),
    15: ("info", "libro"),
    16: ("orden", "celda"),
    17: ("aviso",),
    18: ("pregunta",),
    19: ("orden", "lampara"),
    20: ("orden", "hablante"),
    22: ("prohibicion", "biblioteca"),
    25: ("permiso",),
    27: ("orden", "hablante"),
    30: ("aviso",),
    33: ("orden", "hablante", "libro"),
    36: ("info", "libro"),
    37: ("aviso",),
    39: ("aviso",),
    40: ("aviso", "lampara"),
    41: ("aviso",),
    42: ("aviso", "lampara"),
    44: ("orden", "personaje"),
    45: ("orden", "sitio"),
    46: ("orden", "libro"),
    51: ("prohibicion", "biblioteca"),
    52: ("permiso", "scriptorium"),
}

NUM_FRASES = 56  # el índice 56 es la frase vacía del motor: ninguna


def _tabla() -> np.ndarray:
    columnas = {nombre: i for i, nombre in enumerate(TIPOS + LUGARES + OBJETOS)}
    tabla = np.zeros((NUM_FRASES + 1, len(columnas)), np.float32)
    for frase in range(NUM_FRASES):
        for valor in _CLASES.get(frase, ("info",)):
            tabla[frase, columnas[valor]] = 1
    return tabla


# Una fila por frase. La de «ninguna» es toda ceros.
SIGNIFICADO = _tabla()
SIGNIFICADO.flags.writeable = False
