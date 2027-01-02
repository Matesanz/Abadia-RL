"""Train PPO (with or without memory) and compare it with a random agent.

    python examples/train_ppo.py --steps 1000000 --processes 8 --memory
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from abadia_rl import VisibleObserver  # importing it registers Abadia-v0


def make_envs(n: int, seed: int, max_steps: int, window: int | None) -> VecMonitor:
    # One game per process: DummyVecEnv does not work with more than one environment.
    return make_vec_env(
        "Abadia-v0", n_envs=n, seed=seed, vec_env_cls=SubprocVecEnv,
        env_kwargs={"max_episode_steps": max_steps, "observer": VisibleObserver(window)},
    )


def evaluate(model, episodes: int, seed: int, max_steps: int, window: int | None) -> dict[str, float]:
    """Mean over `episodes` games. With model=None it plays at random."""
    env = gym.make("Abadia-v0", max_episode_steps=max_steps, observer=VisibleObserver(window))
    env.action_space.seed(seed)
    totals = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        memory, start, done, ret = None, np.ones(1, bool), False, 0.0
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, memory = model.predict(obs, state=memory, episode_start=start)
            obs, r, terminated, truncated, info = env.step(int(action))
            done, start, ret = terminated or truncated, np.zeros(1, bool), ret + r
        totals.append((ret, info["progress"], info["screens_visited"], info["obsequium"]))
    env.close()
    names = ("return", "progress", "screens", "obsequium")
    return dict(zip(names, np.mean(totals, axis=0).round(2).tolist()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=5_000, help="steps per game")
    p.add_argument("--memory", action="store_true", help="use RecurrentPPO (LSTM)")
    p.add_argument("--window", type=int, default=15, help="side of the window; 0 is the whole room")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=10, help="evaluation games")
    p.add_argument("--output", type=Path, default=Path("models/ppo"))
    a = p.parse_args()
    window = a.window or None

    envs = make_envs(a.processes, a.seed, a.max_steps, window)
    common_kwargs = dict(
        batch_size=512, gamma=0.999, ent_coef=0.01, seed=a.seed,
        tensorboard_log="logs", device="auto", verbose=1,
    )
    if a.memory:
        # The LSTM goes through the sequences step by step: with short segments and fewer
        # epochs, training on the CPU is bearable.
        model = RecurrentPPO(
            "MultiInputLstmPolicy", envs, n_steps=128, n_epochs=4,
            policy_kwargs=dict(lstm_hidden_size=128, shared_lstm=True, enable_critic_lstm=False),
            **common_kwargs,
        )
    else:
        model = PPO("MultiInputPolicy", envs, n_steps=512, **common_kwargs)
    model.learn(a.steps)
    envs.close()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(a.output)

    print("random:", evaluate(None, a.episodes, 10_000, a.max_steps, window))
    print("PPO   :", evaluate(model, a.episodes, 10_000, a.max_steps, window))


if __name__ == "__main__":
    main()
