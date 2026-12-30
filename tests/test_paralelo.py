import gymnasium as gym
import numpy as np
import pytest

import abadia_rl  # noqa: F401
from abadia_rl import datos

pytest.importorskip("stable_baselines3")
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from abadia_rl.paralelo import PartidasParalelas  # noqa: E402

try:
    datos.comprueba()
except FileNotFoundError as e:
    pytest.skip(str(e), allow_module_level=True)

CAMPOS = ("dia", "momento", "x", "y", "progreso", "obsequium")


class Rompe(gym.Wrapper):
    def step(self, accion):
        raise ValueError("a propósito")


def juega(env, pasos=400):
    env.seed(7)
    salida = [env.reset()]
    rng = np.random.default_rng(0)
    for _ in range(pasos):
        salida.append(env.step(rng.choice(4, env.num_envs, p=[0.04, 0.7, 0.13, 0.13])))
    env.close()
    return salida


def test_da_lo_mismo_que_subprocvecenv():
    partidas = [lambda: gym.make("abadia_rl:Abadia-v0", max_episode_steps=150)] * 3
    esperada = juega(SubprocVecEnv(partidas))
    obtenida = juega(PartidasParalelas(partidas, CAMPOS))
    np.testing.assert_equal(obtenida[0], dict(esperada[0]))
    finales = 0
    for (obs, r, fin, infos), (obs2, r2, fin2, infos2) in zip(obtenida[1:], esperada[1:]):
        np.testing.assert_equal(obs, dict(obs2))
        np.testing.assert_array_equal(r, r2.astype(np.float32))
        np.testing.assert_array_equal(fin, fin2)
        for f, i, i2 in zip(fin, infos, infos2):
            assert all(i[c] == i2[c] for c in CAMPOS)
            if f:
                finales += 1
                assert i["TimeLimit.truncated"] == i2["TimeLimit.truncated"]
                np.testing.assert_equal(i["terminal_observation"], i2["terminal_observation"])
    assert finales >= 6


def test_avisa_si_falla_una_partida():
    env = PartidasParalelas([lambda: Rompe(gym.make("Abadia-v0"))] * 2, CAMPOS)
    env.reset()
    with pytest.raises(RuntimeError, match="a propósito"):
        env.step(np.zeros(2, int))
    env.close()


def test_avisa_si_muere_un_proceso(monkeypatch):
    monkeypatch.setattr("abadia_rl.paralelo.REVISION", 0.2)
    env = PartidasParalelas([lambda: gym.make("Abadia-v0")] * 2, CAMPOS)
    env.reset()
    env._procesos[1].kill()
    with pytest.raises(RuntimeError, match=r"\[1\]"):
        env.step(np.zeros(2, int))
    env.close()
