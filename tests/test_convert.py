import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")
from gymnasium import spaces  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

path = Path(__file__).parents[1] / "examples" / "convert_old_models.py"
spec = importlib.util.spec_from_file_location("convert_old_models", path)
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)


def old_net(path):
    """A small network saved with the old observation names."""
    import gymnasium as gym

    class Env(gym.Env):
        observation_space = spaces.Dict(
            {"casillas": spaces.Box(-1, 3, (2, 3, 3), np.int8), "estado": spaces.Box(-1, 1, (5,), np.float32)}
        )
        action_space = spaces.Discrete(9)

        def reset(self, *, seed=None, options=None):
            return self.observation_space.sample(), {}

    model = PPO("MultiInputPolicy", Env(), n_steps=8, batch_size=8, device="cpu")
    model.foco = 0.75
    model.save(path)
    return model


def test_a_converted_network_plays_the_same(tmp_path):
    old = old_net(tmp_path / "old.zip")
    assert convert.convert_net(tmp_path / "old.zip", tmp_path / "new.zip")
    new = PPO.load(tmp_path / "new.zip", device="cpu")
    assert new.focus == 0.75
    for _ in range(20):
        obs = old.observation_space.sample()
        renamed = {"cells": obs["casillas"], "state": obs["estado"]}
        logits = [m.policy.get_distribution(m.policy.obs_to_tensor(o)[0]).distribution.logits for m, o in ((old, obs), (new, renamed))]
        assert torch.equal(*logits)


def test_a_converted_training_keeps_its_memory(tmp_path):
    old_net(tmp_path / "net.zip")
    obs = {"casillas": np.zeros((2, 2, 3, 3)), "estado": np.ones((2, 5))}
    memory = {"cabe": 25, "partidas": [(3, -2, obs, np.arange(2), np.ones(2), None)], "entradas": 7}
    everything = {"red": (tmp_path / "net.zip").read_bytes(), "pasos": 10, "memoria": memory, "rng_imita": None, "conteos": {}}
    (tmp_path / "ultimo.pkl").write_bytes(pickle.dumps(everything))
    assert convert.convert_training(tmp_path / "ultimo.pkl", tmp_path / "latest.pkl")
    new = pickle.loads((tmp_path / "latest.pkl").read_bytes())
    assert new.keys() == {"net", "steps", "memory", "imitation_rng", "counts"}
    assert (new["memory"]["capacity"], new["memory"]["added"]) == (25, 7)
    assert new["memory"]["games"][0][2].keys() == {"cells", "state"}


def test_the_folder_is_converted_and_the_original_kept(tmp_path, monkeypatch):
    old, new = tmp_path / "modelos", tmp_path / "models"
    (old / "x" / "arranques").mkdir(parents=True)
    (old / "guia").mkdir()
    start = {"partida": "text", "edad": 3, "obsequium": 31, "ultima_frase": 56, "pergamino_leido": False}
    (old / "x" / "arranques" / "1.3-0-2-0.json").write_text(json.dumps(start))
    (old / "x" / "registro.txt").write_text("log")
    np.savez(old / "guia" / "0.npz", a=np.arange(3), gana=np.ones(3, bool))
    torch.save({"features_extractor.junta.0.weight": torch.ones(2)}, old / "guia" / "0.pt")
    monkeypatch.setattr("sys.argv", ["convert_old_models.py", str(old), str(new)])
    convert.main()
    saved = json.loads((new / "x" / "starts" / "1.3-0-2-0.json").read_text())
    assert saved == {"game": "text", "age": 3, "obsequium": 31, "last_phrase": 56, "parchment_read": False}
    assert (new / "x" / "log.txt").read_text() == "log"
    assert sorted(np.load(new / "guide" / "0.npz").files) == ["a", "won"]
    assert list(torch.load(new / "guide" / "0.pt", weights_only=True)) == ["features_extractor.join.0.weight"]
    assert json.loads((old / "x" / "arranques" / "1.3-0-2-0.json").read_text()) == start
