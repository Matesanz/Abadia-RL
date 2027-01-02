import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture
def ar(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    spec = importlib.util.spec_from_file_location("add_clock", EXAMPLES / "add_clock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clock_of_a_saved_game_restarts_every_hour(ar):
    state = np.zeros((6, 169), np.float32)
    state[:, 23] = [1, 1, 1, 1, 2, 2]
    for n, hour in enumerate([4, 4, 4, 5, 5, 5]):
        state[n, 24 + hour] = 1
    assert ar.clock_of(state) * 1000 == pytest.approx([0, 1, 2, 0, 0, 1])


def test_new_input_does_not_change_the_network_output(ar):
    old, new = torch.nn.Linear(5, 3), torch.nn.Linear(6, 3)
    new.load_state_dict(ar.widen(old.state_dict(), new.state_dict()))
    x = torch.rand(4, 5)
    assert torch.allclose(old(x), new(torch.cat((x, torch.rand(4, 1)), 1)))
