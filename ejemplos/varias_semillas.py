"""Entrena a la vez varias redes que solo se diferencian en la semilla, y al acabar las compara.

    uv run ejemplos/varias_semillas.py --nombre prueba --semillas 1 2 3 4 --partidas 64

Con --desde, todas empiezan como copias de un entrenamiento anterior, que no se toca. --pasos es el
total, contando los que ya llevaba:

    uv run ejemplos/varias_semillas.py --nombre gen2 --desde modelos/prueba-s2 --semillas 1 2 3 4 --pasos 20000000

Se puede parar con Ctrl+C y continuar después añadiendo --seguir a la misma orden.
"""

import argparse
import contextlib
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import torch
from evaluar import evalua


def repite(proceso: subprocess.Popen, nombre: str) -> None:
    for linea in proceso.stdout:
        with contextlib.suppress(OSError):  # si se ha cerrado el terminal, hay que seguir leyendo
            print(f"[{nombre}] {linea}", end="", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nombre", required=True, help="cada red se guarda en modelos/<nombre>-s<semilla>")
    p.add_argument("--semillas", type=int, nargs="+", required=True)
    p.add_argument("--partidas", type=int, default=64, help="partidas a la vez de cada red")
    p.add_argument("--pasos", type=int, default=10_000_000, help="pasos de cada red, en total")
    p.add_argument("--hilos", type=int, default=1, help="hilos de torch de cada red")
    p.add_argument("--foco", type=float, nargs="+", default=[0.0], help="con varios valores, entrena cada semilla con cada uno")
    p.add_argument("--entropia", type=float, nargs="+", default=[0.02], help="igual: entrena cada semilla con cada valor")
    p.add_argument("--ritmo", type=float, default=3e-4, help="cuánto cambia cada red en cada aprendizaje (learning rate)")
    p.add_argument("--reloj", action="store_true", help="las redes ven cuánto lleva el momento del día. Para dárselo a una ya entrenada, anade_reloj.py")
    p.add_argument("--curiosidad", type=float, default=1.0, help="cuánto pesa el premio por pisar zonas poco vistas. 0 lo quita")
    p.add_argument("--dispositivo", default="cpu", help="cpu o cuda. Con más de 64 neuronas compensa cuda")
    p.add_argument("--neuronas", type=int, default=64, help="por capa, en todas las redes")
    p.add_argument("--descubre", type=float, nargs="+", default=[0.0], help="igual: entrena cada semilla con cada valor")
    p.add_argument("--arranque", type=int, nargs="+", metavar="DIA MOMENTO", help="parte de las partidas empieza ahí. La sexta es 3. Admite varias parejas")
    p.add_argument("--parte-arranque", type=float, default=0.5, help="con --arranque, qué parte de las partidas")
    p.add_argument("--curriculo", type=float, nargs="+", default=[0.0], help="igual: entrena cada semilla con cada valor")
    p.add_argument("--tramos", type=float, default=0.0, help="con --arranque, qué parte de lo que imita sale de las que avanzan, por zona de salida")
    p.add_argument("--carpeta", type=Path, default=Path("modelos"))
    p.add_argument("--desde", type=Path, help="carpeta de un entrenamiento del que partir")
    p.add_argument("--seguir", action="store_true", help="continúa desde lo último guardado")
    a = p.parse_args()

    redes = {
        f"{a.nombre}{f'-f{foco * 100:.0f}' if len(a.foco) > 1 else ''}{f'-e{e * 100:g}' if len(a.entropia) > 1 else ''}"
        f"{f'-d{d * 100:.0f}' if len(a.descubre) > 1 else ''}{f'-c{c * 100:.0f}' if len(a.curriculo) > 1 else ''}-s{s}": (s, foco, e, d, c)
        for foco in a.foco for e in a.entropia for d in a.descubre for c in a.curriculo for s in a.semillas
    }
    empezadas = [n for n in redes if (a.carpeta / n / "ultimo.pkl").exists()]
    if empezadas and not a.seguir:
        raise SystemExit(f"Ya existen {', '.join(empezadas)}. Usa --seguir o cambia --nombre.")
    if a.desde and not (a.desde / "ultimo.pkl").exists():
        raise SystemExit(f"No hay ningún entrenamiento en {a.desde}")
    if a.desde:
        for nombre in redes.keys() - set(empezadas):
            (a.carpeta / nombre).mkdir(parents=True, exist_ok=True)
            (a.carpeta / nombre / "origen.txt").write_text(f"{a.desde}\n")
            shutil.copy2(a.desde / "ultimo.pkl", a.carpeta / nombre / "ultimo.pkl")
        empezadas = list(redes)

    procesos = {}
    for nombre, (semilla, foco, entropia, descubre, curriculo) in redes.items():
        orden = [
            sys.executable, str(Path(__file__).with_name("entrenar_curiosidad.py")), "--nombre", nombre,
            "--semilla", str(semilla), "--partidas", str(a.partidas), "--pasos", str(a.pasos),
            "--hilos", str(a.hilos), "--foco", str(foco), "--entropia", str(entropia), "--descubre", str(descubre), "--ritmo", str(a.ritmo), "--curiosidad", str(a.curiosidad), *(["--reloj"] if a.reloj else []), "--neuronas", str(a.neuronas), "--dispositivo", a.dispositivo, "--curriculo", str(curriculo),
            "--carpeta", str(a.carpeta), *(["--seguir"] if nombre in empezadas else []),
            *(["--arranque", *map(str, a.arranque), "--parte-arranque", str(a.parte_arranque), "--tramos", str(a.tramos)] if a.arranque else []),
        ]
        procesos[nombre] = subprocess.Popen(
            orden, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True,  # así Ctrl+C les llega una sola vez, desde aquí
        )
    lectores = [threading.Thread(target=repite, args=(p, n)) for n, p in procesos.items()]
    for h in lectores:
        h.start()

    parado = False

    def para(*_) -> None:
        nonlocal parado
        if not parado:
            parado = True
            for proceso in procesos.values():
                if proceso.poll() is None:
                    proceso.send_signal(signal.SIGINT)
            with contextlib.suppress(OSError):
                print("\nParando y guardando...", flush=True)

    for aviso in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # el último, al cerrar el terminal
        signal.signal(aviso, para)
    for proceso in procesos.values():
        proceso.wait()
    for h in lectores:
        h.join()
    if parado:
        raise SystemExit("Parado. Para continuar, repite la orden con --seguir.")

    print("\nResultados")
    torch.set_num_threads(1)
    for nombre, proceso in procesos.items():
        if proceso.returncode:
            print(f"{nombre}: ha fallado, mira su error más arriba")
        else:
            print(f"{nombre}: {evalua(a.carpeta / nombre / 'final.zip', 60)}", flush=True)


if __name__ == "__main__":
    main()
