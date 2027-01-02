"""Mide redes de desde_cero.py jugando partidas enteras, siempre desde el principio y siempre las mismas semillas.

    uv run ejemplos/mide_desde_cero.py modelos/desde-cero/g1-tiempo/red.pt modelos/desde-cero/g1-pistas/red.pt --partidas 180
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from desde_cero import IBONUS, ICOMP, IFASE, IOBS, JUGANDO, Partidas, carga_red

MOMENTOS = ("noche", "prima", "tercia", "sexta", "nona", "vísperas", "completas")


def mide(partidas: Partidas, red: torch.nn.Module, cuantas: int, temperatura: float, semilla: int, d: str) -> list[dict]:
    V, n = partidas.v, partidas.n
    pendientes, cual, previo, hechas = list(range(semilla, semilla + cuantas))[::-1], [None] * n, np.zeros_like(partidas.v["datos"]), []
    jugadas = [[] for _ in range(n)]

    def manda(k: int) -> None:
        cual[k], jugadas[k] = pendientes.pop() if pendientes else None, []
        if cual[k] is not None:
            partidas.empieza(k, cual[k], np.zeros(0, np.uint8))

    def juega(vivo: np.ndarray, acciones: np.ndarray) -> None:
        partidas.paso(acciones, activas)
        for k in activas:
            if vivo[k]:
                jugadas[k].append(int(acciones[k]))
                if V["fin"][k, 0]:
                    f = V["datos"][k]
                    hechas.append(dict(semilla=cual[k], fase=int(f[IFASE]), bonus=int(f[IBONUS]), obsequium=int(previo[k, IOBS]),
                                       ganada=int(f[ICOMP]), pasos=len(jugadas[k]), jugadas=jugadas[k]))
                    manda(k)
        previo[:] = V["datos"]

    for k in range(n):
        manda(k)
    while activas := [k for k in range(n) if cual[k] is not None]:
        vivo = V["vivo"][:, 0] == JUGANDO
        with torch.no_grad():
            l, _ = red(torch.as_tensor(V["casillas"], device=d), torch.as_tensor(V["estado"], device=d))
            acciones = torch.multinomial((l / temperatura).softmax(1), 1)[:, 0].cpu().numpy()
        juega(vivo, acciones)
    return hechas


def resume(hechas: list[dict]) -> dict:
    fases, b = np.array([h["fase"] for h in hechas]), [h["bonus"] for h in hechas]
    return dict(
        partidas=len(hechas), ganadas=sum(h["ganada"] for h in hechas), fase=round(float(fases.mean()), 2), fase_max=int(fases.max()),
        con_pistas=sum(x > 0 for x in b), pistas=round(float(np.mean([x.bit_count() for x in b])), 2),
        cuales={hex(1 << i): c for i in range(16) if (c := sum(x >> i & 1 for x in b))},
        dias={f"día {d}": int((fases // 7 + 1 >= d).sum()) for d in range(2, 8)},
        acaban={f"{f // 7 + 1} {MOMENTOS[f % 7]}": c for f, c in collections.Counter(fases.tolist()).most_common(6)},
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("redes", nargs="+", type=Path)
    p.add_argument("--partidas", type=int, default=180)
    p.add_argument("--a-la-vez", type=int, default=60)
    p.add_argument("--temperatura", type=float, nargs="+", default=[1.0])
    p.add_argument("--semilla", type=int, default=50_000)
    p.add_argument("--dispositivo", default="cuda")
    p.add_argument("--guarda", action="store_true", help="deja las jugadas de cada partida junto a la red")
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    partidas = Partidas(min(a.a_la_vez, a.partidas))
    try:
        for ruta in a.redes:
            for t in a.temperatura:
                hechas = mide(partidas, carga_red(ruta, a.dispositivo).eval(), a.partidas, t, a.semilla, a.dispositivo)
                print(json.dumps(dict(red=str(ruta), temperatura=t, **resume(hechas)), ensure_ascii=False), flush=True)
                if a.guarda:
                    ruta.with_name(f"{ruta.stem}-T{t}.json").write_text(json.dumps(hechas))
    finally:
        partidas.cierra()


if __name__ == "__main__":
    main()
