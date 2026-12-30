"""Mide en este ordenador cuántas partidas a la vez convienen y si la GPU ayuda.

    uv run ejemplos/medir_entrenamiento.py

Entrena de verdad unos segundos con cada combinación y dice en qué se va el tiempo.
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import torch
from entrenar_curiosidad import GuardaBuenas, crea

TANDA = 8192


def cronometra(objeto, nombre: str, tiempos: dict[str, float], clave: str) -> None:
    original = getattr(objeto, nombre)

    def medida(*args, **kw):
        t = time.perf_counter()
        try:
            return original(*args, **kw)
        finally:
            tiempos[clave] += time.perf_counter() - t

    setattr(objeto, nombre, medida)


def mide(partidas: int, dispositivo: str, hilos: int, tandas: int) -> tuple[float, dict[str, float]]:
    torch.set_num_threads(hilos)
    env, modelo = crea(partidas, 0, dispositivo, TANDA)
    try:
        modelo.learn(TANDA, callback=GuardaBuenas())  # calentamiento: arrancar las partidas y la GPU no cuenta
        tiempos = dict.fromkeys(("jugar", "decidir", "aprender"), 0.0)
        cronometra(env, "step", tiempos, "jugar")
        cronometra(modelo.policy, "forward", tiempos, "decidir")
        cronometra(modelo, "train", tiempos, "aprender")
        t = time.perf_counter()
        modelo.learn(TANDA * tandas, reset_num_timesteps=False, callback=GuardaBuenas())
        total = time.perf_counter() - t
    finally:
        env.close()
    return TANDA * tandas / total, {c: v / total for c, v in tiempos.items()}


def main() -> None:
    nucleos = len(os.sched_getaffinity(0))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--partidas", type=int, nargs="+", help="por defecto, según los núcleos")
    p.add_argument("--hilos", type=int, nargs="+", default=[1, 4], help="hilos de torch que probar en la CPU")
    p.add_argument("--tandas", type=int, default=8, help="tandas de 8.192 pasos por combinación")
    a = p.parse_args()
    partidas = a.partidas or [n for n in (8, 16, 32, 64, 128, 256) if n <= 8 * nucleos]
    casos = [("cpu", h) for h in a.hilos if h <= nucleos]
    print(f"{platform.processor() or platform.machine()}, {nucleos} hilos de CPU, torch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        casos.append(("cuda", 1))
    else:
        print("Torch no encuentra ninguna GPU: solo se mide la CPU")

    print(f"\n{'dispositivo':<12}{'hilos':>6}{'partidas':>10}{'pasos/s':>10}{'jugar':>8}{'decidir':>9}{'aprender':>10}{'resto':>7}")
    resultados = []
    for dispositivo, hilos in casos:
        for n in partidas:
            ritmo, reparto = mide(n, dispositivo, hilos, a.tandas)
            resultados.append((ritmo, dispositivo, hilos, n))
            print(
                f"{dispositivo:<12}{hilos:>6}{n:>10}{ritmo:>10,.0f}{reparto['jugar']:>8.0%}{reparto['decidir']:>9.0%}"
                f"{reparto['aprender']:>10.0%}{1 - sum(reparto.values()):>7.0%}", flush=True,
            )
    ritmo, dispositivo, hilos, n = max(resultados)
    print(
        f"\nLo más rápido: 10 millones de pasos en unos {1e7 / ritmo / 60:.0f} minutos con\n"
        f"  uv run ejemplos/entrenar_curiosidad.py --nombre prueba --partidas {n} --dispositivo {dispositivo} --hilos {hilos}"
    )


if __name__ == "__main__":
    main()
