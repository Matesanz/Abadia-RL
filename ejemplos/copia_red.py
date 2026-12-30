"""Pasa lo aprendido a una red de otro tamaño: la nueva copia a la entrenada y luego se sigue con `varias_semillas.py --desde`.

    python ejemplos/copia_red.py --desde modelos/gen25-s1 --nombre gen25-s1-256 --neuronas 256 --arranque 2 3 3 3

En la primera ronda juega la entrenada. En las siguientes juega la nueva y la entrenada le dice qué habría hecho
(DAgger, Ross et al. 2011): así aprende también a salir de los sitios a los que la llevan sus propios errores.

Con --relevo aprende de varias a la vez, cada una en los momentos que mejor juega:

    python ejemplos/copia_red.py --desde modelos/gen30-s1 --nombre dos-en-una --neuronas 256 --maestra modelos/gen28-s1 --relevo 5.4=modelos/gen30-s1
"""

import argparse
import io
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from entrenar_curiosidad import crea, tipo_compacto
from stable_baselines3 import PPO


class Maestras:
    """Una red entrenada, con otras que la relevan en algunos momentos del día."""

    def __init__(self, principal: Path, relevos: dict[tuple[int, int], Path], temperatura: float) -> None:
        self.temperatura = temperatura
        self.principal = PPO.load(principal / "final.zip", device="cpu").policy
        self.relevos = {m: PPO.load(c / "final.zip", device="cpu").policy for m, c in relevos.items()}

    def __call__(self, obs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        entrada, _ = self.principal.obs_to_tensor(obs)
        quiere, valor = self.principal.get_distribution(entrada).distribution.logits, self.principal.predict_values(entrada)
        dias, momentos = np.rint(obs["estado"][:, 23] * 7), obs["estado"][:, 24:31].argmax(1)
        for (dia, momento), red in self.relevos.items():
            if (toca := (dias == dia) & (momentos == momento)).any():
                parte, _ = red.obs_to_tensor({c: v[toca] for c, v in obs.items()})
                quiere[toca], valor[toca] = red.get_distribution(parte).distribution.logits, red.predict_values(parte)
        return (quiere / self.temperatura).log_softmax(1), valor


def juega(env, obs: dict, actor, maestra: Maestras, pasos: int, datos: list) -> dict:
    """Juega `actor`, o las maestras si no hay, y apunta lo que ve con las probabilidades y el valor que le da `maestra`."""
    for _ in range(pasos // env.num_envs):
        with torch.no_grad():
            quiere, valor = maestra(obs)
            juega_con = quiere if actor is None else actor.get_distribution(actor.obs_to_tensor(obs)[0]).distribution.logits
            acciones = torch.distributions.Categorical(logits=juega_con).sample().cpu().numpy()
        guardada = {c: a.astype(tipo_compacto(a.dtype)) for c, a in obs.items()}
        datos.append((guardada, quiere.cpu().numpy(), valor.cpu().numpy()[:, 0]))
        obs, _, _, _ = env.step(acciones)
    return obs


def aprende(alumna, datos: list, segundos: float, dispositivo: str) -> str:
    """Copia las probabilidades y el valor. Guarda aparte los últimos pasos para medir."""
    obs = {c: np.concatenate([d[0][c] for d in datos]) for c in datos[0][0]}
    quiere, valor = (torch.as_tensor(np.concatenate([d[k] for d in datos]), device=dispositivo) for k in (1, 2))
    n, escala = len(valor), valor.var()
    aparte = n // 20
    optimizador = torch.optim.Adam(alumna.parameters(), 1e-3)

    def errores(i: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        entrada = {c: torch.as_tensor(a[i], device=dispositivo).float() for c, a in obs.items()}
        copia = alumna.get_distribution(entrada).distribution.logits
        kl = F.kl_div(copia, quiere[i].log_softmax(1), log_target=True, reduction="batchmean")
        return kl, F.mse_loss(alumna.predict_values(entrada)[:, 0], valor[i]) / escala

    rng, t0 = np.random.default_rng(0), time.time()
    while (gastado := (time.time() - t0) / segundos) < 1:
        for grupo in optimizador.param_groups:
            grupo["lr"] = 1e-3 * (1 - gastado) + 1e-5
        kl, error = errores(rng.integers(n - aparte, size=4096))
        optimizador.zero_grad()
        (kl + 0.5 * error).backward()
        optimizador.step()
    with torch.no_grad():
        kl, error = errores(np.arange(n - aparte, n)[:50_000])
    return f"{n:,} pasos: divergencia {kl:.4f}, error del valor {error:.4f} de su varianza"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--desde", type=Path, required=True, help="carpeta de la red entrenada, con final.zip y ultimo.pkl")
    p.add_argument("--nombre", required=True)
    p.add_argument("--neuronas", type=int, required=True, help="por capa")
    p.add_argument("--arranque", type=int, nargs="+", default=[], metavar="DIA MOMENTO", help="la mitad de las partidas empieza ahí, donde ya llegó la entrenada")
    p.add_argument("--maestra", type=Path, help="carpeta de la red a la que copia. Si no se dice, la de --desde, de la que siempre salen las partidas buenas y los arranques")
    p.add_argument("--relevo", nargs="+", default=[], metavar="DIA.MOMENTO=CARPETA", help="en ese momento copia a otra red")
    p.add_argument("--temperatura", type=float, default=1.0, help="menos de 1: copia a las maestras jugando con menos azar")
    p.add_argument("--rondas", type=int, default=4)
    p.add_argument("--pasos", type=int, default=400_000, help="por ronda")
    p.add_argument("--segundos", type=float, default=60, help="de aprendizaje por ronda")
    p.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--carpeta", type=Path, default=Path("modelos"))
    a = p.parse_args()

    carpeta = a.carpeta / a.nombre
    carpeta.mkdir(parents=True)
    arranques = None
    if a.arranque:
        shutil.copytree(a.desde / "arranques", carpeta / "arranques")
        arranques = ((carpeta / "arranques").resolve(), list(zip(a.arranque[::2], a.arranque[1::2], strict=True)), 0.5)
    env, modelo = crea(64, 0, "cpu", arranques=arranques, neuronas=a.neuronas)
    try:
        relevos = {tuple(map(int, m.split("."))): Path(c) for m, c in (r.split("=") for r in a.relevo)}
        maestra, alumna = Maestras(a.maestra or a.desde, relevos, a.temperatura), modelo.policy
        anterior = PPO.load(a.desde / "final.zip", device="cpu").policy.state_dict()
        if all(v.shape == anterior[c].shape for c, v in alumna.state_dict().items()):
            alumna.load_state_dict(anterior)  # del mismo tamaño: no hace falta empezar de cero
        obs, datos = env.reset(), []
        for ronda in range(a.rondas):
            obs = juega(env, obs, alumna if ronda else None, maestra, a.pasos, datos)
            alumna.to(a.dispositivo)
            print(f"Ronda {ronda + 1}, {aprende(alumna, datos, a.segundos, a.dispositivo)}", flush=True)
            alumna.to("cpu")
    finally:
        env.close()

    red = io.BytesIO()
    modelo.save(red)
    todo = pickle.loads((a.desde / "ultimo.pkl").read_bytes())
    todo["red"] = red.getvalue()
    (carpeta / "ultimo.pkl").write_bytes(pickle.dumps(todo))
    (carpeta / "origen.txt").write_text(f"copia de {a.maestra or a.desde} con {a.neuronas} neuronas por capa {' '.join(a.relevo)}, lo demás de {a.desde}\n")
    modelo.save(carpeta / "final.zip")


if __name__ == "__main__":
    main()
