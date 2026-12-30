import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
EJEMPLOS = Path(__file__).parents[1] / "ejemplos"


@pytest.fixture
def ar(monkeypatch):
    monkeypatch.syspath_prepend(str(EJEMPLOS))
    spec = importlib.util.spec_from_file_location("anade_reloj", EJEMPLOS / "anade_reloj.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_el_reloj_de_una_partida_guardada_vuelve_a_cero_en_cada_momento(ar):
    estado = np.zeros((6, 169), np.float32)
    estado[:, 23] = [1, 1, 1, 1, 2, 2]
    for n, momento in enumerate([4, 4, 4, 5, 5, 5]):
        estado[n, 24 + momento] = 1
    assert ar.reloj_de(estado) * 1000 == pytest.approx([0, 1, 2, 0, 0, 1])


def test_la_entrada_nueva_no_cambia_lo_que_hace_la_red(ar):
    vieja, nueva = torch.nn.Linear(5, 3), torch.nn.Linear(6, 3)
    nueva.load_state_dict(ar.amplia(vieja.state_dict(), nueva.state_dict()))
    x = torch.rand(4, 5)
    assert torch.allclose(vieja(x), nueva(torch.cat((x, torch.rand(4, 1)), 1)))
