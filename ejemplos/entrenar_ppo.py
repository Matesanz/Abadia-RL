"""Entrena PPO (con o sin memoria) y lo compara con un agente aleatorio.

    python ejemplos/entrenar_ppo.py --pasos 1000000 --procesos 8 --memoria
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from abadia_rl import ObservadorVisible  # al importar se registra Abadia-v0


def crea_entornos(n: int, semilla: int, max_pasos: int, ventana: int | None) -> VecMonitor:
    # Una partida por proceso: DummyVecEnv no sirve con más de un entorno.
    return make_vec_env(
        "Abadia-v0", n_envs=n, seed=semilla, vec_env_cls=SubprocVecEnv,
        env_kwargs={"max_episode_steps": max_pasos, "observador": ObservadorVisible(ventana)},
    )


def evalua(modelo, episodios: int, semilla: int, max_pasos: int, ventana: int | None) -> dict[str, float]:
    """Media de `episodios` partidas. Con modelo=None juega al azar."""
    env = gym.make("Abadia-v0", max_episode_steps=max_pasos, observador=ObservadorVisible(ventana))
    env.action_space.seed(semilla)
    totales = []
    for ep in range(episodios):
        obs, info = env.reset(seed=semilla + ep)
        memoria, inicio, fin, retorno = None, np.ones(1, bool), False, 0.0
        while not fin:
            if modelo is None:
                accion = env.action_space.sample()
            else:
                accion, memoria = modelo.predict(obs, state=memoria, episode_start=inicio)
            obs, r, terminado, cortado, info = env.step(int(accion))
            fin, inicio, retorno = terminado or cortado, np.zeros(1, bool), retorno + r
        totales.append((retorno, info["progreso"], info["pantallas_visitadas"], info["obsequium"]))
    env.close()
    nombres = ("retorno", "progreso", "pantallas", "obsequium")
    return dict(zip(nombres, np.mean(totales, axis=0).round(2).tolist()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--pasos", type=int, default=1_000_000)
    p.add_argument("--procesos", type=int, default=4)
    p.add_argument("--max-pasos", type=int, default=5_000, help="pasos por partida")
    p.add_argument("--memoria", action="store_true", help="usa RecurrentPPO (LSTM)")
    p.add_argument("--ventana", type=int, default=15, help="lado de la ventana; 0 es la sala entera")
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--episodios", type=int, default=10, help="partidas de evaluación")
    p.add_argument("--salida", type=Path, default=Path("modelos/ppo"))
    a = p.parse_args()
    ventana = a.ventana or None

    envs = crea_entornos(a.procesos, a.semilla, a.max_pasos, ventana)
    comun = dict(
        batch_size=512, gamma=0.999, ent_coef=0.01, seed=a.semilla,
        tensorboard_log="registros", device="auto", verbose=1,
    )
    if a.memoria:
        # La LSTM recorre las secuencias paso a paso: con tramos cortos y menos
        # épocas el entrenamiento en CPU es soportable.
        modelo = RecurrentPPO(
            "MultiInputLstmPolicy", envs, n_steps=128, n_epochs=4,
            policy_kwargs=dict(lstm_hidden_size=128, shared_lstm=True, enable_critic_lstm=False),
            **comun,
        )
    else:
        modelo = PPO("MultiInputPolicy", envs, n_steps=512, **comun)
    modelo.learn(a.pasos)
    envs.close()
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(a.salida)

    print("azar :", evalua(None, a.episodios, 10_000, a.max_pasos, ventana))
    print("PPO  :", evalua(modelo, a.episodios, 10_000, a.max_pasos, ventana))


if __name__ == "__main__":
    main()
