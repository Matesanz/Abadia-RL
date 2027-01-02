"""Convert the files saved before the repository was translated into English, when names were in Spanish.

    uv run examples/convert_old_models.py modelos models

It copies the whole folder: networks (.zip and .pt), trainings that can be resumed (ultimo.pkl), starts, guide games and
wins. The originals are left untouched, and files already present in the new folder are skipped.
"""

import argparse
import io
import json
import pickle
import shutil
import zipfile
from pathlib import Path

import torch
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file

PATHS = {
    "guia": "guide", "ganadas": "wins", "arranques": "starts", "pesos": "weights",
    "ultimo.pkl": "latest.pkl", "registro.txt": "log.txt", "origen.txt": "origin.txt",
}
OBS = {"casillas": "cells", "estado": "state"}
NET_SETTINGS = {"foco": "focus", "descubre": "discovery", "tramos": "segments", "usado": "used"}
TRAINING = {
    "red": "net", "pasos": "steps", "memoria": "memory", "hallazgos": "discoveries", "avances": "advances",
    "rng_imita": "imitation_rng", "conteos": "counts",
}
MEMORY = {"cabe": "capacity", "partidas": "games", "entradas": "added"}
START = {"partida": "game", "edad": "age", "ultima_frase": "last_phrase", "pergamino_leido": "parchment_read"}
WIN = {"red": "net", "semilla": "seed", "temperatura": "temperature", "acciones": "actions"}


def renamed(d: dict, names: dict[str, str]) -> dict:
    return {names.get(k, k): v for k, v in d.items()}


def convert_net(source: Path | io.BytesIO, target: Path | io.BytesIO) -> bool:
    """A Stable-Baselines3 .zip. False if it does not use the observations that were renamed."""
    data, _, _ = load_from_zip_file(source, device="cpu")
    space = data["observation_space"]
    if not isinstance(space, spaces.Dict) or not OBS.keys() <= space.spaces.keys():
        return False
    if isinstance(source, io.BytesIO):
        source.seek(0)
    algorithm = RecurrentPPO if "lstm_hidden_size" in data["policy_kwargs"] else PPO
    space = spaces.Dict(renamed(space.spaces, OBS))
    model = algorithm.load(source, device="cpu", custom_objects={"observation_space": space})
    for old, new in NET_SETTINGS.items():
        if old in vars(model):
            setattr(model, new, vars(model).pop(old))
    if isinstance(model._last_obs, dict):
        model._last_obs = renamed(model._last_obs, OBS)
    model.save(target)
    return True


def convert_training(source: Path, target: Path) -> bool:
    everything = renamed(pickle.loads(source.read_bytes()), TRAINING)
    if "net" not in everything:
        return False
    net = io.BytesIO()
    if convert_net(io.BytesIO(everything["net"]), net):
        everything["net"] = net.getvalue()
    for name in ("memory", "discoveries", "advances"):
        if name in everything:
            memory = everything[name] = renamed(everything[name], MEMORY)
            memory["games"] = [(*g[:2], renamed(g[2], OBS), *g[3:]) for g in memory["games"]]
    target.write_bytes(pickle.dumps(everything))
    return True


def convert_student(source: Path, target: Path) -> bool:
    weights = torch.load(source, map_location="cpu", weights_only=True)
    old, new = "features_extractor.junta.", "features_extractor.join."
    if not any(k.startswith(old) for k in weights):
        return False
    torch.save({k.replace(old, new): v for k, v in weights.items()}, target)
    return True


def convert_guide_games(source: Path, target: Path) -> bool:
    """They can take up 1 GB, so they are copied without loading them."""
    with zipfile.ZipFile(source) as old:
        if "gana.npy" not in old.namelist():
            return False
        with zipfile.ZipFile(target, "w") as new:
            for name in old.namelist():
                with old.open(name) as a, new.open("won.npy" if name == "gana.npy" else name, "w", force_zip64=True) as b:
                    shutil.copyfileobj(a, b, 1 << 20)
    return True


def convert_json(source: Path, target: Path) -> bool:
    d = json.loads(source.read_text())
    names = START if "partida" in d else WIN if "acciones" in d else None
    if names is None:
        return False
    target.write_text(json.dumps(renamed(d, names)))
    return True


CONVERTERS = {
    ".zip": convert_net, ".pkl": convert_training, ".pt": convert_student, ".npz": convert_guide_games,
    ".json": convert_json,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="old folder")
    p.add_argument("target", type=Path, help="new folder")
    a = p.parse_args()
    if not a.source.is_dir():
        p.error(f"{a.source} is not a folder")
    if a.target.resolve().is_relative_to(a.source.resolve()):
        p.error("the new folder cannot be inside the old one")

    converted = copied = skipped = 0
    failed = []
    for source in sorted(a.source.rglob("*")):
        if not source.is_file() or source.suffix == ".tmp":
            continue
        target = a.target.joinpath(*(PATHS.get(part, part) for part in source.relative_to(a.source).parts))
        if target.exists():
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f"{target.name}.tmp{target.suffix}")  # an interrupted conversion leaves no broken file
        try:
            if source.suffix in CONVERTERS and CONVERTERS[source.suffix](source, temp):
                converted += 1
            else:
                shutil.copy2(source, temp)
                copied += 1
            temp.replace(target)
        except Exception as error:  # one unreadable file does not stop the others
            temp.unlink(missing_ok=True)
            failed.append(f"{source}: {type(error).__name__}: {error}")
    print(f"{converted} converted, {copied} copied as they were, {skipped} already there, {len(failed)} failed")
    for line in failed:
        print("  failed:", line)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
