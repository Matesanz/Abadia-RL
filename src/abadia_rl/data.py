"""Locate or download the original game data, which is not included in the repository."""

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


def folder() -> Path:
    """The `roms` folder; the files go inside, in `abadia/`."""
    if path := os.environ.get("ABADIA_ROMS"):
        return Path(path).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "abadia-rl" / "roms"


def check() -> Path:
    root = folder()
    missing = [n for n in SHA256 if not (root / "abadia" / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing game data in {root / 'abadia'}: {', '.join(missing)}. "
            "Run `abadia-data` to download it or point ABADIA_ROMS to your `roms` folder."
        )
    return root


def download() -> Path:
    target = folder() / "abadia"
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        file = target / name
        if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == expected:
            continue
        with urllib.request.urlopen(URL + name, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"{name} does not match the expected checksum")
        file.write_bytes(data)
    return target


def main() -> int:
    print(f"Game data in {download()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
