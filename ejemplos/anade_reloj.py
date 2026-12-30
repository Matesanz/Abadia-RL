"""Da a una red ya entrenada el reloj: cuánto lleva el momento del día. Se conecta con peso cero, así que juega igual hasta que aprende a usarlo.

    python ejemplos/anade_reloj.py --desde modelos/gen31-s1 --nombre gen31-s1-reloj --neuronas 256
    python ejemplos/varias_semillas.py --desde modelos/gen31-s1-reloj --neuronas 256 --reloj ...
"""

import argparse
import io
import pickle
from pathlib import Path

import numpy as np
import torch
from entrenar_curiosidad import crea
from stable_baselines3 import PPO

from abadia_rl.observaciones import RELOJ


def reloj_de(estado: np.ndarray) -> np.ndarray:
    """El de una partida guardada desde el principio, por los cambios de día y momento."""
    cuando = np.column_stack((estado[:, 23], estado[:, 24:31].argmax(1)))
    n = np.arange(len(estado))
    empieza = np.r_[True, (cuando[1:] != cuando[:-1]).any(1)]
    return ((n - np.maximum.accumulate(n * empieza)) / RELOJ).astype(estado.dtype)


def amplia(pesos: dict[str, torch.Tensor], forma: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Añade una entrada, la última, con peso cero en las capas que miran la observación."""
    return {
        c: v if v.shape == forma[c].shape else torch.cat((v, v.new_zeros(len(v), 1)), 1) for c, v in pesos.items()
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--desde", type=Path, required=True)
    p.add_argument("--nombre", required=True)
    p.add_argument("--neuronas", type=int, default=64)
    p.add_argument("--carpeta", type=Path, default=Path("modelos"))
    a = p.parse_args()

    carpeta = a.carpeta / a.nombre
    carpeta.mkdir(parents=True)
    todo = pickle.loads((a.desde / "ultimo.pkl").read_bytes())
    env, modelo = crea(1, 0, "cpu", neuronas=a.neuronas, reloj=True)
    env.close()
    vieja = PPO.load(io.BytesIO(todo["red"]), device="cpu").policy.state_dict()
    modelo.policy.load_state_dict(amplia(vieja, modelo.policy.state_dict()))
    modelo.num_timesteps = todo["pasos"]
    red = io.BytesIO()
    modelo.save(red)
    todo["red"] = red.getvalue()
    todo["memoria"]["partidas"] = [
        (*q[:2], q[2] | {"estado": np.column_stack((q[2]["estado"], reloj_de(q[2]["estado"])))}, *q[3:])
        for q in todo["memoria"]["partidas"]
    ]
    # De las que no empiezan al principio no se sabe la hora. Al entrenar aparecen otras enseguida.
    todo["hallazgos"]["partidas"], todo["avances"]["partidas"] = [], []
    (carpeta / "ultimo.pkl").write_bytes(pickle.dumps(todo))
    (carpeta / "origen.txt").write_text(f"{a.desde} con reloj\n")
    modelo.save(carpeta / "final.zip")


if __name__ == "__main__":
    main()
