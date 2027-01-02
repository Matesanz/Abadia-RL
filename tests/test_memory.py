import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

path = Path(__file__).parents[1] / "examples" / "train_curiosity.py"
spec = importlib.util.spec_from_file_location("train_curiosity", path)
ec = sys.modules["train_curiosity"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)


def play(games, started_ahead=False, origins=(0, 0, 0)):
    """Run games given as lists of (progress, reward, curiosity) through KeepGoodGames."""
    model = SimpleNamespace(memory=ec.Memory(), discoveries=ec.Memory(), advances=ec.Memory(), gamma=1.0, _last_obs=None)
    save = ec.KeepGoodGames()
    save.model = model
    save.in_play = [None]
    save.best, save.origin, save.first_advance = [None], [None], [None]
    for game, x0 in zip(games, origins):
        for n, (progress, reward, curiosity) in enumerate(game):
            model._last_obs = {"x": np.full((1, 1), n, np.float32)}
            save.locals = {
                "actions": np.array([n]), "rewards": np.array([reward + curiosity]),
                "infos": [{"progress": progress, "curiosity": curiosity, "started_ahead": started_ahead, "day": 0, "hour": 0, "x": x0, "y": 0, "height": 0}], "dones": np.array([n == len(game) - 1]),
            }
            save._on_step()
    return model


def test_discoveries_span_last_advance_to_last_new_zone():
    m = play([[(0, 0, 1), (1, 10, 1), (1, 0, 0), (1, 0, 0.5), (1, 0, 0), (1, -2, 0)]])
    [(progress, order, _, actions, returns, _)] = m.memory.games
    assert (progress, order, actions.tolist(), returns.tolist()) == (1, -2, [0, 1], [10, 10])
    [(progress, order, obs, actions, returns, _)] = m.discoveries.games
    assert (progress, order, actions.tolist()) == (1, 0.5, [2, 3])
    assert obs["x"].ravel().tolist() == [2, 3] and returns.tolist() == [0.5, 0.5]


def test_discoveries_sort_by_progress_then_by_new_zones():
    far = [(0, 0, 0), (2, 10, 0), (2, 0, 0.1)]
    little, much = ([(0, 0, 0), (1, 10, 0), (1, 0, c)] for c in (0.25, 0.75))
    m = play([little, much, far])
    assert [p[0] for p in m.discoveries.games] == [2, 1, 1]
    assert [round(p[1], 2) for p in m.discoveries.games] == [0.1, 0.75, 0.25]


def test_no_discovery_without_new_zones():
    assert not play([[(0, 0, 0), (1, 10, 0), (1, -2, 0)]]).discoveries.games


def test_a_long_game_is_kept_whole():
    m = play([[(0, 0, 0)] * 999 + [(1, 10, 0)], [(0, 0, 0), (1, 10, 0)]])
    short, long = m.memory.games
    assert (len(short[3]), len(long[3])) == (2, 1000)
    assert long[2]["x"].ravel().tolist() == list(range(1000)) and long[3].tolist() == list(range(1000))


class Corridor(ec.gym.Env):
    """A fake game: each step advances 8 cells, and from 16 on it is hour 3."""

    observation_space = action_space = ec.gym.spaces.Discrete(10)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = int((options or {"game": "0"})["game"])
        self.obsequium = 31
        return self.x, {}

    def save(self):
        return str(self.x)

    def step(self, action):
        self.x += 8 * (action != 2)
        self.obsequium -= 2 * (action == 3)
        info = {
            "day": 1, "hour": 3 if self.x >= 16 else 0, "expelled": action == 1, "x": self.x, "y": 0, "height": 0,
            "last_phrase": 12, "parchment_read": False, "obsequium": self.obsequium,
        }
        return self.x, 0.0, False, False, info


def read(folder):
    return {p.stem: ec.json.loads(p.read_text()) for p in folder.glob("*.json")}


def test_advanced_games_start_where_others_arrived(tmp_path):
    full, advanced = (ec.AdvancedStarts(Corridor(), tmp_path, [(1, 3)], k, advanced=k == 1) for k in range(2))
    assert advanced.reset(seed=0)[0] == 0  # none saved yet
    assert not advanced.step(0)[4]["started_ahead"]
    full.reset(seed=0)
    for _ in range(3):
        info = full.step(0)[4]
    assert not info["started_ahead"]
    assert {z: (g["game"], g["age"]) for z, g in read(tmp_path).items()} == {"1.3-0-2-0": ("16", 0), "1.3-0-3-0": ("24", 1)}
    (tmp_path / "weights").write_text('{"1.3-0-2-0": 0.0, "1.3-0-3-0": 1.0}')
    assert advanced.reset()[0] == 24
    assert advanced.step(0)[4]["started_ahead"]
    assert read(tmp_path)["1.3-0-4-0"]["age"] == 1  # counted from when the hour began, not from the start of the game


def test_each_zone_keeps_the_earliest_arrival(tmp_path):
    env = ec.AdvancedStarts(Corridor(), tmp_path, [(1, 3)], 0, advanced=False)
    for actions, age in (((0, 0, 2, 2, 0), 3), ((0, 0, 0), 1), ((0, 0, 2, 0), 1)):
        env.reset(seed=0)
        for a in actions:
            env.step(a)
        assert read(tmp_path)["1.3-0-3-0"]["age"] == age


def test_each_zone_keeps_the_arrival_with_most_obsequium(tmp_path):
    env = ec.AdvancedStarts(Corridor(), tmp_path, [(1, 3)], 0, advanced=False)
    for actions, obsequium, age in (((3, 0, 0), 29, 1), ((0, 0, 2, 0), 31, 2), ((3, 0, 0), 31, 2)):
        env.reset(seed=0)
        for a in actions:
            env.step(a)
        saved = read(tmp_path)["1.3-0-3-0"]
        assert (saved["obsequium"], saved["age"]) == (obsequium, age)


def test_expelled_games_are_not_saved(tmp_path):
    full = ec.AdvancedStarts(Corridor(), tmp_path, [(1, 3)], 0, advanced=False)
    full.reset(seed=0)
    for _ in range(5):
        full.step(1)
    assert not list(tmp_path.iterdir())


def test_ahead_games_keep_the_shortest_advance_per_zone():
    short = [(1, 0, 0.5), (2, 10, 0), (2, 0, 0)]
    long = [(1, 0, 0.5), (1, 0, 0), (2, 10, 0), (2, 0, 0), (3, 10, 0)]  # only counts up to the first advance
    m = play([long, short, long], started_ahead=True, origins=(0, 0, 8))
    assert not m.memory.games and not m.discoveries.games
    assert [(p[0], p[1], p[5]) for p in m.advances.games] == [(2, -2, "0.0-0-0-0"), (2, -3, "0.0-0-1-0")]
    assert m.advances.games[1][4].tolist() == [10.5, 10, 10]
    m = play([short, long], started_ahead=True)
    assert [p[1] for p in m.advances.games] == [-2]  # the longer one does not replace it


def test_starts_prefer_rare_and_uncertain_zones(tmp_path):
    for zone in ("2.3-0-1-0", "2.3-0-2-0", "2.3-0-3-0"):
        (tmp_path / f"{zone}.json").write_text("{}")
    counts = {(2, 3, 0, 2, 0): 99, (2, 3, 0, 4, 0): 99, (2, 3, 0, 6, 0): 3, (1, 3, 0, 6, 0): 999}

    def weights(curriculum):
        spread = ec.StartWeights(SimpleNamespace(counts=counts), tmp_path, [(2, 3)], curriculum)
        # From zone 1 it always advances, from 2 half of the time and from 3 never.
        for n in range(20):
            for x, advance in ((8, True), (16, n % 2 == 0), (24, False)):
                for progress, done in ((10, False), (12 if advance else 10, True)):
                    info = {"started_ahead": True, "day": 2, "hour": 3, "height": 0, "x": x, "y": 0, "progress": progress}
                    spread.locals = {"dones": [done], "infos": [info]}
                    spread._on_step()
        spread._on_rollout_start()
        return ec.json.loads((tmp_path / "weights").read_text())

    rare, uncertain = weights(0.0), weights(1.0)
    assert rare["2.3-0-3-0"] == pytest.approx(5 * rare["2.3-0-1-0"]) and rare["2.3-0-1-0"] == pytest.approx(rare["2.3-0-2-0"])
    assert uncertain["2.3-0-2-0"] > 3 * max(uncertain["2.3-0-1-0"], uncertain["2.3-0-3-0"])
    assert sum(rare.values()) == pytest.approx(1) and sum(uncertain.values()) == pytest.approx(1)


def test_old_advances_are_cut_at_the_first_one():
    gamma, rewards = 0.9, np.array([0.5, 0, 10, 0, 0.5, 10], np.float32)
    m = ec.Memory()
    m.add(12, -6, {"x": np.arange(6)}, np.arange(6), rewards, gamma, "0-1-0")
    expected = ec.Memory()
    expected.add(11, -3, {"x": np.arange(3)}, np.arange(3), rewards[:3], gamma, "2.3-0-1-0")
    a, b = ec._up_to_first_advance(m.games[0], gamma), expected.games[0]
    assert a[:2] == b[:2] and a[5] == b[5] and a[3].tolist() == b[3].tolist()
    assert a[4] == pytest.approx(b[4], abs=1e-5)
