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


def juega(partidas, arrancada=False, salidas=(0, 0, 0)):
    """Pasa por GuardaBuenas partidas dadas como listas de (progreso, premio, curiosidad)."""
    modelo = SimpleNamespace(memoria=ec.Memoria(), hallazgos=ec.Memoria(), avances=ec.Memoria(), gamma=1.0, _last_obs=None)
    guarda = ec.GuardaBuenas()
    guarda.model = modelo
    guarda.jugadas = [None]
    guarda.mejor, guarda.salida, guarda.primero = [None], [None], [None]
    for partida, x0 in zip(partidas, salidas):
        for n, (progreso, premio, curiosidad) in enumerate(partida):
            modelo._last_obs = {"x": np.full((1, 1), n, np.float32)}
            guarda.locals = {
                "actions": np.array([n]), "rewards": np.array([premio + curiosidad]),
                "infos": [{"progreso": progreso, "curiosidad": curiosidad, "arrancada": arrancada, "dia": 0, "momento": 0, "x": x0, "y": 0, "altura": 0}], "dones": np.array([n == len(partida) - 1]),
            }
            guarda._on_step()
    return modelo


def test_los_hallazgos_empiezan_tras_el_ultimo_avance_y_acaban_en_la_ultima_zona_nueva():
    m = juega([[(0, 0, 1), (1, 10, 1), (1, 0, 0), (1, 0, 0.5), (1, 0, 0), (1, -2, 0)]])
    [(progreso, orden, _, acciones, retornos, _)] = m.memoria.partidas
    assert (progreso, orden, acciones.tolist(), retornos.tolist()) == (1, -2, [0, 1], [10, 10])
    [(progreso, orden, obs, acciones, retornos, _)] = m.hallazgos.partidas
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


def test_una_partida_larga_se_guarda_entera():
    m = juega([[(0, 0, 0)] * 999 + [(1, 10, 0)], [(0, 0, 0), (1, 10, 0)]])
    corta, larga = m.memoria.partidas
    assert (len(corta[3]), len(larga[3])) == (2, 1000)
    assert larga[2]["x"].ravel().tolist() == list(range(1000)) and larga[3].tolist() == list(range(1000))


class Pasillo(ec.gym.Env):
    """Una partida de mentira: cada paso avanza 8 casillas, y desde la 16 es el momento 3."""

    observation_space = action_space = ec.gym.spaces.Discrete(10)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = int((options or {"partida": "0"})["partida"])
        self.obsequium = 31
        return self.x, {}

    def guarda(self):
        return str(self.x)

    def step(self, accion):
        self.x += 8 * (accion != 2)
        self.obsequium -= 2 * (accion == 3)
        info = {
            "dia": 1, "momento": 3 if self.x >= 16 else 0, "expulsado": accion == 1, "x": self.x, "y": 0, "altura": 0,
            "ultima_frase": 12, "pergamino_leido": False, "obsequium": self.obsequium,
        }
        return self.x, 0.0, False, False, info


def lee(carpeta):
    return {p.stem: ec.json.loads(p.read_text()) for p in carpeta.glob("*.json")}


def test_las_avanzadas_empiezan_donde_llegaron_otras(tmp_path):
    entera, avanzada = (ec.Arranques(Pasillo(), tmp_path, [(1, 3)], k, avanzada=k == 1) for k in range(2))
    assert avanzada.reset(seed=0)[0] == 0  # aún no hay ninguna guardada
    assert not avanzada.step(0)[4]["arrancada"]
    entera.reset(seed=0)
    for _ in range(3):
        info = entera.step(0)[4]
    assert not info["arrancada"]
    assert {z: (g["partida"], g["edad"]) for z, g in lee(tmp_path).items()} == {"1.3-0-2-0": ("16", 0), "1.3-0-3-0": ("24", 1)}
    (tmp_path / "pesos").write_text('{"1.3-0-2-0": 0.0, "1.3-0-3-0": 1.0}')
    assert avanzada.reset()[0] == 24
    assert avanzada.step(0)[4]["arrancada"]
    assert lee(tmp_path)["1.3-0-4-0"]["edad"] == 1  # cuenta desde que empezó el momento, no desde el arranque


def test_de_cada_zona_queda_la_que_antes_llega(tmp_path):
    env = ec.Arranques(Pasillo(), tmp_path, [(1, 3)], 0, avanzada=False)
    for acciones, edad in (((0, 0, 2, 2, 0), 3), ((0, 0, 0), 1), ((0, 0, 2, 0), 1)):
        env.reset(seed=0)
        for a in acciones:
            env.step(a)
        assert lee(tmp_path)["1.3-0-3-0"]["edad"] == edad


def test_de_cada_zona_queda_la_que_llega_con_mas_obsequium(tmp_path):
    env = ec.Arranques(Pasillo(), tmp_path, [(1, 3)], 0, avanzada=False)
    for acciones, obsequium, edad in (((3, 0, 0), 29, 1), ((0, 0, 2, 0), 31, 2), ((3, 0, 0), 31, 2)):
        env.reset(seed=0)
        for a in acciones:
            env.step(a)
        guardada = lee(tmp_path)["1.3-0-3-0"]
        assert (guardada["obsequium"], guardada["edad"]) == (obsequium, edad)


def test_no_guarda_una_partida_expulsada(tmp_path):
    entera = ec.Arranques(Pasillo(), tmp_path, [(1, 3)], 0, avanzada=False)
    entera.reset(seed=0)
    for _ in range(5):
        entera.step(1)
    assert not list(tmp_path.iterdir())


def test_de_las_arrancadas_queda_el_avance_mas_corto_de_cada_zona():
    corta = [(1, 0, 0.5), (2, 10, 0), (2, 0, 0)]
    larga = [(1, 0, 0.5), (1, 0, 0), (2, 10, 0), (2, 0, 0), (3, 10, 0)]  # solo cuenta hasta el primer avance
    m = juega([larga, corta, larga], arrancada=True, salidas=(0, 0, 8))
    assert not m.memoria.partidas and not m.hallazgos.partidas
    assert [(p[0], p[1], p[5]) for p in m.avances.partidas] == [(2, -2, "0.0-0-0-0"), (2, -3, "0.0-0-1-0")]
    assert m.avances.partidas[1][4].tolist() == [10.5, 10, 10]
    m = juega([corta, larga], arrancada=True)
    assert [p[1] for p in m.avances.partidas] == [-2]  # la más larga no la desplaza


def test_los_arranques_prefieren_las_zonas_raras_y_las_inciertas(tmp_path):
    for zona in ("2.3-0-1-0", "2.3-0-2-0", "2.3-0-3-0"):
        (tmp_path / f"{zona}.json").write_text("{}")
    conteos = {(2, 3, 0, 2, 0): 99, (2, 3, 0, 4, 0): 99, (2, 3, 0, 6, 0): 3, (1, 3, 0, 6, 0): 999}

    def pesos(curriculo):
        reparte = ec.ReparteArranques(SimpleNamespace(conteos=conteos), tmp_path, [(2, 3)], curriculo)
        # Desde la zona 1 siempre avanza, desde la 2 la mitad de las veces y desde la 3 nunca.
        for n in range(20):
            for x, avanza in ((8, True), (16, n % 2 == 0), (24, False)):
                for progreso, fin in ((10, False), (12 if avanza else 10, True)):
                    info = {"arrancada": True, "dia": 2, "momento": 3, "altura": 0, "x": x, "y": 0, "progreso": progreso}
                    reparte.locals = {"dones": [fin], "infos": [info]}
                    reparte._on_step()
        reparte._on_rollout_start()
        return ec.json.loads((tmp_path / "pesos").read_text())

    raras, inciertas = pesos(0.0), pesos(1.0)
    assert raras["2.3-0-3-0"] == pytest.approx(5 * raras["2.3-0-1-0"]) and raras["2.3-0-1-0"] == pytest.approx(raras["2.3-0-2-0"])
    assert inciertas["2.3-0-2-0"] > 3 * max(inciertas["2.3-0-1-0"], inciertas["2.3-0-3-0"])
    assert sum(raras.values()) == pytest.approx(1) and sum(inciertas.values()) == pytest.approx(1)


def test_los_avances_de_antes_se_recortan_al_primero():
    gamma, premios = 0.9, np.array([0.5, 0, 10, 0, 0.5, 10], np.float32)
    m = ec.Memoria()
    m.mete(12, -6, {"x": np.arange(6)}, np.arange(6), premios, gamma, "0-1-0")
    esperada = ec.Memoria()
    esperada.mete(11, -3, {"x": np.arange(3)}, np.arange(3), premios[:3], gamma, "2.3-0-1-0")
    a, b = ec._al_primer_avance(m.partidas[0], gamma), esperada.partidas[0]
    assert a[:2] == b[:2] and a[5] == b[5] and a[3].tolist() == b[3].tolist()
    assert a[4] == pytest.approx(b[4], abs=1e-5)
