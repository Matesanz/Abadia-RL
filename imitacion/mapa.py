"""Caminos más cortos por toda la abadía, con las mismas reglas de andar del motor (Personaje.cpp y RejillaPantalla.cpp)."""

import collections
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

PISTAS = Path(__file__).parent / "pistas"
CAMINOS = json.loads((PISTAS / "caminos.json").read_text())
ATASCOS = {tuple(p) for p in CAMINOS["atascos"]}  # (x, y, altura, orientación): ahí se empuja y no se pasa
DELANTE = [(1, 0), (0, -1), (-1, 0), (0, 1)]  # hacia dónde avanza cada orientación
TABLA = [(0, 1, -1, 0, 1, -2, 2, -1), (1, 0, 0, 1, -2, -2, -1, -2), (0, -1, 1, 0, -2, 1, -2, 1), (-1, 0, 0, -1, 1, 1, 1, 2)]
CERRADO = 99  # altura de lo que no se conoce: no se pasa

Postura = tuple[int, int, int, bool, bool, int]


class Mapa(dict):
    """(planta, x, y) -> altura. Recuerda adónde se va desde cada postura, y lo olvida si cambia una casilla."""

    def __init__(self, *a) -> None:
        super().__init__(*a)
        self.vistas = {}

    def pop(self, k):
        self.vistas.clear()
        return super().pop(k)

    def __setitem__(self, k, v) -> None:
        if self.get(k) != v:
            self.vistas.clear()
            super().__setitem__(k, v)


def lee_mapa() -> Mapa:
    return Mapa({(p, x, y): h for p, x, y, h in np.load(PISTAS / "mapa.npz")["casillas"].tolist()})


def planta(altura: int) -> int:
    return 0 if altura < 0xD else 22 if altura >= 0x18 else 11


def avanza(suelo: dict, q: Postura) -> Postura | None:
    """Dónde acaba quien avanza desde esa postura, o None si no puede."""
    x, y, h, en, girado, o = q
    if not en and (x, y, h, o) in ATASCOS:
        return None
    base = planta(h)
    t = TABLA[o]
    d = 6 if en else 4
    px, py = x + t[d], y + t[d + 1]

    def sube(j, i):
        return suelo.get((base, px + j * t[2] + i * t[0], py + j * t[3] + i * t[1]), CERRADO) - (h - base)

    ax, ay = DELANTE[o]
    al_reves = o in (1, 2)
    if not en:
        a, b = sube(0, 1), sube(0, 2)
        a = a if a == b else 2
        if a == 0:
            return x + ax, y + ay, h, en, girado, o
        if a not in (1, -1):
            return None
        n = 2 if al_reves else 1
        return x + ax * n, y + ay * n, h + a, True, girado, o
    a, b = sube(1, 1), sube(0, 1)
    if not girado:
        if a not in (1, -1):
            return None
        if a == b:
            n = 1 if al_reves else 2
            return x + ax * n, y + ay * n, h + a, False, girado, o
        return x + ax, y + ay, h + a, True, girado, o
    return (x + ax, y + ay, h, en, girado, o) if (b if al_reves else a) == 0 else None


def gira(q: Postura, sentido: int) -> Postura:
    x, y, h, en, girado, o = q
    return x, y, h, en, (not girado) if en else girado, (o + sentido) & 3


def camino(
    suelo: dict, q: Postura, fin: Callable, prohibe: Callable | None = None, tope: float = float("inf")
) -> list[int] | None:
    """Jugadas hasta una postura que cumpla `fin` sin pisar las que cumplan `prohibe`, o None si no hay camino."""
    viene = {q: None}
    cola = collections.deque([q])
    vistas = suelo.vistas if isinstance(suelo, Mapa) else {}
    while cola:
        z = cola.popleft()
        if fin(z):
            jugadas = []
            while viene[z]:
                z, a = viene[z]
                jugadas.append(a)
            return jugadas[::-1]
        if len(viene) > tope:
            break
        salidas = vistas.get(z)
        if salidas is None:
            n = avanza(suelo, z)
            salidas = vistas[z] = (((1, n),) if n else ()) + ((2, gira(z, 1)), (3, gira(z, -1)))
        for a, n in salidas:
            if n not in viene and not (prohibe and prohibe(n)):
                viene[n] = (z, a)
                cola.append(n)
    return None
