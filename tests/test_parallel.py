import gymnasium as gym
import numpy as np
import pytest

import abadia_rl  # noqa: F401
from abadia_rl import data

pytest.importorskip("stable_baselines3")
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from abadia_rl.parallel import ParallelGames  # noqa: E402

try:
    data.check()
except FileNotFoundError as e:
    pytest.skip(str(e), allow_module_level=True)

FIELDS = ("day", "hour", "x", "y", "progress", "obsequium")


class Breaks(gym.Wrapper):
    def step(self, action):
        raise ValueError("on purpose")


def play(env, steps=400):
    env.seed(7)
    output = [env.reset()]
    rng = np.random.default_rng(0)
    for _ in range(steps):
        output.append(env.step(rng.choice(4, env.num_envs, p=[0.04, 0.7, 0.13, 0.13])))
    env.close()
    return output


def test_matches_subprocvecenv():
    games = [lambda: gym.make("abadia_rl:Abadia-v0", max_episode_steps=150)] * 3
    expected = play(SubprocVecEnv(games))
    obtained = play(ParallelGames(games, FIELDS))
    np.testing.assert_equal(obtained[0], dict(expected[0]))
    finals = 0
    for (obs, r, done, infos), (obs2, r2, done2, infos2) in zip(obtained[1:], expected[1:]):
        np.testing.assert_equal(obs, dict(obs2))
        np.testing.assert_array_equal(r, r2.astype(np.float32))
        np.testing.assert_array_equal(done, done2)
        for f, i, i2 in zip(done, infos, infos2):
            assert all(i[c] == i2[c] for c in FIELDS)
            if f:
                finals += 1
                assert i["TimeLimit.truncated"] == i2["TimeLimit.truncated"]
                np.testing.assert_equal(i["terminal_observation"], i2["terminal_observation"])
    assert finals >= 6


def test_reports_a_failing_game():
    env = ParallelGames([lambda: Breaks(gym.make("Abadia-v0"))] * 2, FIELDS)
    env.reset()
    with pytest.raises(RuntimeError, match="on purpose"):
        env.step(np.zeros(2, int))
    env.close()


def test_reports_a_dead_process(monkeypatch):
    monkeypatch.setattr("abadia_rl.parallel.CHECK_EVERY", 0.2)
    env = ParallelGames([lambda: gym.make("Abadia-v0")] * 2, FIELDS)
    env.reset()
    env._processes[1].kill()
    with pytest.raises(RuntimeError, match=r"\[1\]"):
        env.step(np.zeros(2, int))
    env.close()
