"""Localiza o descarga los datos originales del juego, que no se incluyen en el repositorio."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/LaAbadIAdelCrimen/VigasocoSDL-AI/"
    "bdf2d1ba948f50748fb3cfa1e9610736b1e8b211/VigasocoSDL/roms/abadia/"
)
SHA256 = {
    "abadia.dsk": "282d7263c5e0129d5f88b33afe890eb6188b0c79bed9344c4b8562135d49f6f5",
    "GraficosVGA": "5947879e5217a3e3a54db293955c40edc7765c9958d82d58ecc9ede628d2dafe",
    "GraficosCPC": "aeeebc6a3ad95a83ab314dd3a15630f787ea36bfc57ed25e15c0c9c0d26a53b2",
}


def carpeta() -> Path:
    """Carpeta `roms`; los ficheros van dentro, en `abadia/`."""
    if ruta := os.environ.get("ABADIA_ROMS"):
        return Path(ruta).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "abadia-rl" / "roms"


def comprueba() -> Path:
    raiz = carpeta()
    faltan = [n for n in SHA256 if not (raiz / "abadia" / n).is_file()]
    if faltan:
        raise FileNotFoundError(
            f"Faltan datos del juego en {raiz / 'abadia'}: {', '.join(faltan)}. "
            "Ejecuta `abadia-datos` para descargarlos o apunta ABADIA_ROMS a tu carpeta `roms`."
        )
    return raiz


def descarga() -> Path:
    destino = carpeta() / "abadia"
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, esperado in SHA256.items():
        fichero = destino / nombre
        if fichero.is_file() and hashlib.sha256(fichero.read_bytes()).hexdigest() == esperado:
            continue
        with urllib.request.urlopen(URL + nombre, timeout=60) as r:
            datos = r.read()
        if hashlib.sha256(datos).hexdigest() != esperado:
            raise RuntimeError(f"{nombre} no coincide con la suma esperada")
        fichero.write_bytes(datos)
    return destino


def main() -> int:
    print(f"Datos del juego en {descarga()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
