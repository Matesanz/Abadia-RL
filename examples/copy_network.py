"""Move what was learned to a network of another size: the new one copies the trained one, then continue with `multi_seed.py --init-from`.

    python examples/copy_network.py --init-from models/gen25-s1 --name gen25-s1-256 --neurons 256 --start 2 3 3 3

In the first round the trained network plays. In the following ones the new network plays and the trained one says what it
would have done (DAgger, Ross et al. 2011): that way it also learns to get out of the places its own mistakes lead to.

With --substitute it learns from several networks at once, each in the hours it plays best:

    python examples/copy_network.py --init-from models/gen30-s1 --name two-in-one --neurons 256 --teacher models/gen28-s1 --substitute 5.4=models/gen30-s1
"""

import argparse
import io
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from train_curiosity import compact_dtype, make_training


class Teachers:
    """A trained network, plus others that take over at certain hours of the day."""

    def __init__(self, main_teacher: Path, substitutes: dict[tuple[int, int], Path], temperature: float) -> None:
        self.temperature = temperature
        self.main_teacher = PPO.load(main_teacher / "final.zip", device="cpu").policy
        self.substitutes = {m: PPO.load(c / "final.zip", device="cpu").policy for m, c in substitutes.items()}

    def __call__(self, obs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, _ = self.main_teacher.obs_to_tensor(obs)
        wants, value = self.main_teacher.get_distribution(inputs).distribution.logits, self.main_teacher.predict_values(inputs)
        days, hours = np.rint(obs["state"][:, 23] * 7), obs["state"][:, 24:31].argmax(1)
        for (day, hour), net in self.substitutes.items():
            if (mask := (days == day) & (hours == hour)).any():
                part, _ = net.obs_to_tensor({c: v[mask] for c, v in obs.items()})
                wants[mask], value[mask] = net.get_distribution(part).distribution.logits, net.predict_values(part)
        return (wants / self.temperature).log_softmax(1), value


def play(env, obs: dict, actor, teacher: Teachers, steps: int, data: list) -> dict:
    """Play with `actor`, or with the teachers if there is none, and record what it sees with the probabilities and value given by `teacher`."""
    for _ in range(steps // env.num_envs):
        with torch.no_grad():
            wants, value = teacher(obs)
            played_logits = wants if actor is None else actor.get_distribution(actor.obs_to_tensor(obs)[0]).distribution.logits
            actions = torch.distributions.Categorical(logits=played_logits).sample().cpu().numpy()
        saved = {c: a.astype(compact_dtype(a.dtype)) for c, a in obs.items()}
        data.append((saved, wants.cpu().numpy(), value.cpu().numpy()[:, 0]))
        obs, _, _, _ = env.step(actions)
    return obs


def learn(student, data: list, seconds: float, device: str) -> str:
    """Copy the probabilities and the value. The last steps are held out for measuring."""
    obs = {c: np.concatenate([d[0][c] for d in data]) for c in data[0][0]}
    wants, value = (torch.as_tensor(np.concatenate([d[k] for d in data]), device=device) for k in (1, 2))
    n, scale = len(value), value.var()
    holdout = n // 20
    optimizer = torch.optim.Adam(student.parameters(), 1e-3)

    def errors(i: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = {c: torch.as_tensor(a[i], device=device).float() for c, a in obs.items()}
        copied = student.get_distribution(inputs).distribution.logits
        kl = F.kl_div(copied, wants[i].log_softmax(1), log_target=True, reduction="batchmean")
        return kl, F.mse_loss(student.predict_values(inputs)[:, 0], value[i]) / scale

    rng, t0 = np.random.default_rng(0), time.time()
    while (spent := (time.time() - t0) / seconds) < 1:
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 * (1 - spent) + 1e-5
        kl, error = errors(rng.integers(n - holdout, size=4096))
        optimizer.zero_grad()
        (kl + 0.5 * error).backward()
        optimizer.step()
    with torch.no_grad():
        kl, error = errors(np.arange(n - holdout, n)[:50_000])
    return f"{n:,} steps: divergence {kl:.4f}, value error {error:.4f} of its variance"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--init-from", type=Path, required=True, help="folder of the trained network, with final.zip and latest.pkl")
    p.add_argument("--name", required=True)
    p.add_argument("--neurons", type=int, required=True, help="per layer")
    p.add_argument("--start", type=int, nargs="+", default=[], metavar="DAY HOUR", help="half of the games start there, where the trained network has already been")
    p.add_argument("--teacher", type=Path, help="folder of the network to copy. Defaults to --init-from, which always provides the good games and the starts")
    p.add_argument("--substitute", nargs="+", default=[], metavar="DAY.HOUR=FOLDER", help="copy another network at that hour")
    p.add_argument("--temperature", type=float, default=1.0, help="below 1: copy the teachers playing less randomly")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--steps", type=int, default=400_000, help="per round")
    p.add_argument("--seconds", type=float, default=60, help="of learning per round")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--folder", type=Path, default=Path("models"))
    a = p.parse_args()

    folder = a.folder / a.name
    folder.mkdir(parents=True)
    starts = None
    if a.start:
        shutil.copytree(a.init_from / "starts", folder / "starts")
        starts = ((folder / "starts").resolve(), list(zip(a.start[::2], a.start[1::2], strict=True)), 0.5)
    env, model = make_training(64, 0, "cpu", starts=starts, neurons=a.neurons)
    try:
        substitutes = {tuple(map(int, m.split("."))): Path(c) for m, c in (r.split("=") for r in a.substitute)}
        teacher, student = Teachers(a.teacher or a.init_from, substitutes, a.temperature), model.policy
        previous = PPO.load(a.init_from / "final.zip", device="cpu").policy.state_dict()
        if all(v.shape == previous[c].shape for c, v in student.state_dict().items()):
            student.load_state_dict(previous)  # same size: no need to start from scratch
        obs, data = env.reset(), []
        for round_number in range(a.rounds):
            obs = play(env, obs, student if round_number else None, teacher, a.steps, data)
            student.to(a.device)
            print(f"Round {round_number + 1}, {learn(student, data, a.seconds, a.device)}", flush=True)
            student.to("cpu")
    finally:
        env.close()

    net = io.BytesIO()
    model.save(net)
    everything = pickle.loads((a.init_from / "latest.pkl").read_bytes())
    everything["net"] = net.getvalue()
    (folder / "latest.pkl").write_bytes(pickle.dumps(everything))
    (folder / "origin.txt").write_text(f"copy of {a.teacher or a.init_from} with {a.neurons} neurons per layer {' '.join(a.substitute)}, everything else from {a.init_from}\n")
    model.save(folder / "final.zip")


if __name__ == "__main__":
    main()
