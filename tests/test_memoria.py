import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

ruta = Path(__file__).parents[1] / "ejemplos" / "entrenar_curiosidad.py"
spec = importlib.util.spec_from_file_location("entrenar_curiosidad", ruta)
ec = sys.modules["entrenar_curiosidad"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)


def juega(partidas):
    """Pasa por GuardaBuenas partidas dadas como listas de (progreso, premio, curiosidad)."""
    modelo = SimpleNamespace(memoria=ec.Memoria(), hallazgos=ec.Memoria(), gamma=1.0, _last_obs=None)
    guarda = ec.GuardaBuenas()
    guarda.model = modelo
    guarda.obs = {"x": np.zeros((ec.MAX_PASOS, 1, 1), np.float32)}
    guarda.acciones = np.zeros((ec.MAX_PASOS, 1), np.int64)
    guarda.premios = np.zeros((ec.MAX_PASOS, 1), np.float32)
    guarda.curiosidad = np.zeros((ec.MAX_PASOS, 1), np.float32)
    guarda.t, guarda.inicio, guarda.mejor = 0, np.zeros(1, np.int64), [None]
    for partida in partidas:
        for n, (progreso, premio, curiosidad) in enumerate(partida):
            modelo._last_obs = {"x": np.full((1, 1), n, np.float32)}
            guarda.locals = {
                "actions": np.array([n]), "rewards": np.array([premio + curiosidad]),
                "infos": [{"progreso": progreso, "curiosidad": curiosidad}], "dones": np.array([n == len(partida) - 1]),
            }
            guarda._on_step()
    return modelo


def test_los_hallazgos_empiezan_tras_el_ultimo_avance_y_acaban_en_la_ultima_zona_nueva():
    m = juega([[(0, 0, 1), (1, 10, 1), (1, 0, 0), (1, 0, 0.5), (1, 0, 0), (1, -2, 0)]])
    [(progreso, orden, _, acciones, retornos)] = m.memoria.partidas
    assert (progreso, orden, acciones.tolist(), retornos.tolist()) == (1, -2, [0, 1], [10, 10])
    [(progreso, orden, obs, acciones, retornos)] = m.hallazgos.partidas
    assert (progreso, orden, acciones.tolist()) == (1, 0.5, [2, 3])
    assert obs["x"].ravel().tolist() == [2, 3] and retornos.tolist() == [0.5, 0.5]


def test_el_hallazgo_que_mas_zonas_nuevas_pisa_va_primero_pero_manda_el_progreso():
    lejos = [(0, 0, 0), (2, 10, 0), (2, 0, 0.1)]
    poco, mucho = ([(0, 0, 0), (1, 10, 0), (1, 0, c)] for c in (0.25, 0.75))
    m = juega([poco, mucho, lejos])
    assert [p[0] for p in m.hallazgos.partidas] == [2, 1, 1]
    assert [round(p[1], 2) for p in m.hallazgos.partidas] == [0.1, 0.75, 0.25]


def test_sin_zonas_nuevas_no_hay_hallazgo():
    assert not juega([[(0, 0, 0), (1, 10, 0), (1, -2, 0)]]).hallazgos.partidas


class Reloj(ec.gym.Env):
    """Una partida de mentira en la que cada paso avanza un momento del día."""

    observation_space = action_space = ec.gym.spaces.Discrete(10)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = int((options or {"partida": "0"})["partida"])
        return self.t, {}

    def guarda(self):
        return str(self.t)

    def step(self, accion):
        self.t += 1
        info = {"dia": 1, "momento": self.t, "expulsado": accion == 1, "ultima_frase": 12, "pergamino_leido": False}
        return self.t, 0.0, False, False, info


def test_las_avanzadas_empiezan_donde_llegaron_las_enteras(tmp_path):
    entera, avanzada = (ec.Arranques(Reloj(), tmp_path, (1, 3), k, avanzada=k == 1) for k in range(2))
    assert avanzada.reset(seed=0)[0] == 0  # aún no hay ninguna guardada
    assert not avanzada.step(0)[4]["arrancada"]
    entera.reset(seed=0)
    for _ in range(5):
        info = entera.step(0)[4]
    assert not info["arrancada"] and [p.name for p in tmp_path.iterdir()] == ["0-0.json"]
    assert avanzada.reset()[0] == 3
    assert avanzada.step(0)[4]["arrancada"]


def test_no_guarda_una_partida_expulsada(tmp_path):
    entera = ec.Arranques(Reloj(), tmp_path, (1, 3), 0, avanzada=False)
    entera.reset(seed=0)
    for _ in range(5):
        entera.step(1)
    assert not list(tmp_path.iterdir())
