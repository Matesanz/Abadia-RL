import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import abadia_rl  # noqa: F401
from abadia_rl import AbadiaEnv, Accion, ObservadorImagen, datos
from abadia_rl.entorno import progreso

try:
    datos.comprueba()
except FileNotFoundError as e:
    pytest.skip(str(e), allow_module_level=True)


@pytest.fixture
def crea():
    abiertos = []

    def _crea(**kw):
        env = AbadiaEnv(**kw)
        abiertos.append(env)
        return env

    yield _crea
    for env in abiertos:
        env.close()


def juega(env, acciones):
    """Trayectoria comparable: posición, sala y recompensa de cada paso."""
    salida = []
    for a in acciones:
        obs, r, fin, _, info = env.step(a)
        salida.append((obs["estado"].tobytes(), obs["rejilla"].tobytes(), r, info["x"], info["y"]))
        if fin:
            break
    return salida


def test_cumple_la_api_de_gymnasium(crea):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(crea(), skip_render_check=True)


def test_registrado():
    env = gym.make("Abadia-v0")
    env.reset(seed=0)
    env.close()


def test_avanzar_y_girar(crea):
    env = crea(max_esperas_iniciales=0)
    _, i0 = env.reset(seed=0)
    *_, i1 = env.step(Accion.AVANZAR)
    assert (i1["x"], i1["y"]) == (i0["x"] + 1, i0["y"])
    for esperada in (1, 2, 3, 0):
        *_, i = env.step(Accion.IZQUIERDA)
        assert i["orientacion"] == esperada
    *_, i = env.step(Accion.DERECHA)
    assert i["orientacion"] == 3


@pytest.mark.parametrize("frames", [2, 4, 8])
def test_un_giro_por_accion(crea, frames):
    env = crea(frames_por_accion=frames, max_esperas_iniciales=0)
    env.reset(seed=0)
    *_, i = env.step(Accion.IZQUIERDA)
    assert i["orientacion"] == 1


def test_misma_semilla_misma_partida(crea):
    env = crea()
    acciones = np.random.default_rng(0).choice(9, 3000, p=[0.04, 0.6] + [0.36 / 7] * 7)
    env.reset(seed=3)
    primera = juega(env, acciones)
    env.reset(seed=99)  # otra partida en medio: el reinicio no debe dejar rastro
    juega(env, acciones[::-1])
    env.reset(seed=3)
    assert juega(env, acciones) == primera


def test_perder_termina_y_se_puede_reiniciar(crea):
    env = crea(max_esperas_iniciales=0)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(20_000):
        _, r, terminado, _, info = env.step(rng.choice([1, 1, 1, 2, 3]))
        if terminado:
            break
    assert terminado and info["fracasado"] and not info["completado"]
    assert r < 0
    _, info = env.reset()
    assert info["obsequium"] == 31 and not info["fracasado"]


def test_guardar_y_cargar(crea):
    env = crea(max_esperas_iniciales=0)
    env.reset(seed=0)
    for _ in range(5):
        env.step(Accion.AVANZAR)
    *_, antes = env.step(Accion.IZQUIERDA)
    partida = env.guarda()
    for _ in range(50):
        env.step(Accion.AVANZAR)
    _, despues = env.reset(options={"partida": partida})
    for k in ("x", "y", "orientacion", "obsequium", "dia", "momento", "objetos", "pantalla"):
        assert despues[k] == antes[k], k


def test_imagen(crea):
    env = crea(render_mode="rgb_array", observador=ObservadorImagen())
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    imagen = env.render()
    assert imagen.shape == (200, 320, 3) and imagen.std() > 10


def test_espacio_de_acciones_a_medida(crea):
    env = crea(acciones=(Accion.AVANZAR, Accion.IZQUIERDA), max_esperas_iniciales=0)
    assert env.action_space.n == 2
    env.reset(seed=0)
    *_, i = env.step(1)
    assert i["orientacion"] == 1


def test_una_partida_por_proceso(crea):
    crea()
    with pytest.raises(RuntimeError, match="Ya hay una partida"):
        AbadiaEnv()


def test_progreso():
    e = {"dia": 2, "momento": 3, "bonus": 0b101, "completado": False}
    assert progreso(e) == 7 + 3 + 8
