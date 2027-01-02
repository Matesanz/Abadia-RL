"""Partidas enteras en las que se apunta qué hace la guía, para que la alumna lo estudie.

    uv run imitacion/recoge.py modelos/guia/0.npz                          # juega solo la guía
    uv run imitacion/recoge.py modelos/guia/1.npz --alumna modelos/guia/0.pt

Con --alumna, a ratos juega ella y la guía retoma la partida desde donde la deja (DAgger, Ross et al. 2011): así aprende
también a salir de los líos en los que se mete. Solo se apuntan las jugadas de la guía.
"""

import argparse
import collections
import multiprocessing as mp
import signal
import time
import traceback
from pathlib import Path

import alumna
import juego
import numpy as np
import torch
from maestro import AVANZA, DERECHA, IZQUIERDA, NADA, Fin, Maestro

TURNO = 10, 150  # jugadas de la guía antes de ceder
# Desde qué momento (día y momento) puede jugar la alumna. Hasta ahí solo la guía, para practicar también el final.
DESDE = (14, 14, 24, 24, 30, 34, 34, 42, 50, 52, 54, 70)
RED = None


class Turno(Exception):
    """Ha jugado la alumna: la guía tiene que pensar de nuevo desde donde esté."""


class Guia(Maestro):
    def __init__(self, obs: dict, i: dict, semilla: int, red, args) -> None:
        super().__init__(i, semilla)
        self.obs, self.red, self.args = obs, red, args
        self.azar_turnos = np.random.default_rng(semilla)
        self.apuntes = []
        self.de_alumna = self.atascada = 0
        self.desde = DESDE[int(self.azar_turnos.integers(len(DESDE)))]
        self._empieza_turno()

    def _empieza_turno(self) -> None:
        self.quedan = int(self.azar_turnos.integers(*TURNO)) if self.red is not None else float("inf")

    def _mueve(self, a: int) -> None:
        self.obs, _, te, co, self.i = juego.E.step(int(a))
        self.apunta(a, te or co)

    def _juega_alumna(self) -> None:
        parte = self.args.parte
        quieta = 0
        for _ in range(int(self.azar_turnos.exponential(sum(TURNO) / 2 * parte / max(1e-6, 1 - parte))) + 1):
            antes = self.donde()
            a = alumna.elige(self.red, self.obs, self.args.temperatura)
            self._mueve(a)
            self.de_alumna += 1
            quieta = quieta + 1 if a in (AVANZA, IZQUIERDA, DERECHA) and antes == self.donde() else 0
        self.atascada = min(quieta, 40)

    def da(self, a: int, vale: bool = True) -> None:
        self.quedan -= 1
        if self.quedan < 0 and self.i["dia"] * 10 + self.i["momento"] >= self.desde:
            self._juega_alumna()
            self._empieza_turno()
            raise Turno
        if vale:
            apunte = self.obs["casillas"], self.obs["estado"].astype(np.float16), a, self.i["dia"] * 7 + self.i["momento"]
            # si se había quedado empujando contra algo, la corrección cuenta tantas veces como pasos llevaba atascada
            self.apuntes += [apunte] * (1 + (self.atascada if a != NADA else 0))
            self.atascada = 0
        self._mueve(a)

    def juega_momento(self) -> None:
        try:
            super().juega_momento()
        except Turno:
            pass


def _abre(ruta: str | None) -> None:
    global RED
    juego.abre()
    RED = alumna.carga(ruta) if ruta else None


def _tarda(*_) -> None:
    raise Fin("tarda")


def _partida(tarea: tuple) -> tuple:
    semilla, args = tarea
    signal.signal(signal.SIGALRM, _tarda)
    signal.alarm(args.tope)
    try:
        torch.manual_seed(semilla)
        obs, i = juego.E.reset(seed=semilla)
        guia = Guia(obs, i, semilla, RED, args)
        fin = guia.juega()
        signal.alarm(0)
        casillas, estados, jugadas, momentos = zip(*guia.apuntes)
        datos = dict(
            c=np.stack(casillas).astype(np.int8),
            e=np.stack(estados),
            a=np.array(jugadas, np.int8),
            m=np.array(momentos, np.int8),
            n=np.full(len(jugadas), semilla),
            gana=np.full(len(jugadas), fin == "GANA"),
        )
        return (fin, *guia.momento()), len(guia.jugadas), guia.de_alumna, datos
    except Exception:  # una partida rota no para a las demás
        signal.alarm(0)
        return semilla, traceback.format_exc()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("salida", type=Path, help="fichero .npz")
    p.add_argument("--alumna", help="red .pt que juega a ratos")
    p.add_argument("--partidas", type=int, default=90)
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--parte", type=float, default=0.5, help="qué parte del tiempo juega la alumna")
    p.add_argument("--temperatura", type=float, default=0.3)
    p.add_argument("--tope", type=int, default=300, help="segundos como mucho por partida")
    args = p.parse_args()
    t0 = time.time()
    partidas = []
    with mp.Pool(juego.PROCESOS, _abre, (args.alumna,)) as pool:
        tareas = [(args.semilla + k, args) for k in range(args.partidas)]
        for r in pool.imap_unordered(_partida, tareas, chunksize=1):
            if len(r) == 2:
                print("FALLO", *r, flush=True)
            else:
                partidas.append(r)
    finales = collections.Counter(r[0] for r in partidas)
    ganadas = sum(n for (fin, *_), n in finales.items() if fin == "GANA")
    print(f"{args.salida}: {ganadas} ganadas de {args.partidas} en {time.time() - t0:.0f} s", end=" | ")
    print(f"jugadas de la alumna {sum(r[2] for r in partidas) / sum(r[1] for r in partidas):.0%}", end=" | ")
    print("las demás:", {f"{f} {d}.{h}": n for (f, d, h), n in finales.most_common() if f != "GANA"})
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.salida, **{k: np.concatenate([r[3][k] for r in partidas]) for k in partidas[0][3]})
