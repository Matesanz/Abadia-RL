"""Give a trained network the clock: how long the current hour has lasted. It is wired with zero weight, so the network plays the same until it learns to use it.

    python examples/add_clock.py --init-from models/gen31-s1 --name gen31-s1-clock --neurons 256
    python examples/multi_seed.py --init-from models/gen31-s1-clock --neurons 256 --clock ...
"""

import argparse
import io
import pickle
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from train_curiosity import make_training

from abadia_rl.observations import CLOCK_SCALE


def clock_of(state: np.ndarray) -> np.ndarray:
    """The clock of a game saved from its beginning, worked out from the changes of day and hour."""
    when = np.column_stack((state[:, 23], state[:, 24:31].argmax(1)))
    n = np.arange(len(state))
    starts_here = np.r_[True, (when[1:] != when[:-1]).any(1)]
    return ((n - np.maximum.accumulate(n * starts_here)) / CLOCK_SCALE).astype(state.dtype)


def widen(weights: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Add one input, the last one, with zero weight to the layers that look at the observation."""
    return {
        c: v if v.shape == reference[c].shape else torch.cat((v, v.new_zeros(len(v), 1)), 1) for c, v in weights.items()
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--init-from", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--neurons", type=int, default=64)
    p.add_argument("--folder", type=Path, default=Path("models"))
    a = p.parse_args()

    folder = a.folder / a.name
    folder.mkdir(parents=True)
    everything = pickle.loads((a.init_from / "latest.pkl").read_bytes())
    env, model = make_training(1, 0, "cpu", neurons=a.neurons, clock=True)
    env.close()
    old_weights = PPO.load(io.BytesIO(everything["net"]), device="cpu").policy.state_dict()
    model.policy.load_state_dict(widen(old_weights, model.policy.state_dict()))
    model.num_timesteps = everything["steps"]
    net = io.BytesIO()
    model.save(net)
    everything["net"] = net.getvalue()
    everything["memory"]["games"] = [
        (*q[:2], q[2] | {"state": np.column_stack((q[2]["state"], clock_of(q[2]["state"])))}, *q[3:])
        for q in everything["memory"]["games"]
    ]
    # For games that do not start at the beginning the time is unknown. Training soon finds new ones.
    everything["discoveries"]["games"], everything["advances"]["games"] = [], []
    (folder / "latest.pkl").write_bytes(pickle.dumps(everything))
    (folder / "origin.txt").write_text(f"{a.init_from} with clock\n")
    model.save(folder / "final.zip")


if __name__ == "__main__":
    main()
