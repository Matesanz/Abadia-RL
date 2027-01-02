"""PPO with a general reward, curiosity and imitation of its own good games.

    uv run examples/train_curiosity.py --name test --games 32 --steps 10000000

Stop it with Ctrl+C and continue later by adding --resume to the same command.
"""

from __future__ import annotations

import argparse
import collections
import functools
import io
import json
import math
import os
import pickle
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper

from abadia_rl import Rewards, VisibleObserver
from abadia_rl.parallel import ParallelGames

# No tailored rewards: only advancing in the story, keeping the obsequium and not losing.
GENERAL = Rewards(new_screen=0.0, abbot_zone=0.0, script_phrase=0.0)
MAX_STEPS = 20_000  # per game. Each day is about 2,400, and the story ends on the seventh
FIELDS = ("day", "hour", "x", "y", "height", "expelled", "progress", "obsequium", "screens_visited", "mass")
MASS_PHRASE = 23  # «Oremos» ("Let us pray")


class HearsMass(gym.Wrapper):
    """Add to `info` whether a mass has started during the game. The reward does not change."""

    def reset(self, **kw):
        self._mass = False
        return self.env.reset(**kw)

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        self._mass |= MASS_PHRASE in info["phrases"]
        info["mass"] = self._mass
        return obs, r, terminated, truncated, info


def make_game(clock: bool = False) -> gym.Env:
    # Phrases use the original encoding: one slot per phrase.
    return HearsMass(gym.make("Abadia-v0", max_episode_steps=MAX_STEPS, observer=VisibleObserver(15, clock), rewards=GENERAL))


def sees_clock(net: PPO) -> bool:
    return net.observation_space["state"] == VisibleObserver(15, clock=True).space["state"]


class AdvancedStarts(gym.Wrapper):
    """Split training between full games and games that start at an advanced hour.

    During any of `hours`, every game saves its state to `folder` when it steps on each zone of 8x8 cells. Each zone
    keeps the game that arrived with the most obsequium and, on ties, the one that arrived first: with little of it,
    some hours can no longer be passed. The `advanced` games start in one of those zones, more often in the rarely
    visited ones (like Go-Explore, Ecoffet et al. 2021) or, depending on `curriculum`, in those that sometimes lead to
    an advance and sometimes do not (Florensa et al. 2017). Until there is one, they start from the beginning.
    """

    TOO_LATE = 700  # steps: beyond this the game should have moved on, so that state is no use as a start

    def __init__(self, env: gym.Env, folder: Path, hours: list[tuple[int, int]], number: int, advanced: bool) -> None:
        super().__init__(env)
        self.folder, self.hours, self.number, self.advanced = folder, set(hours), number, advanced

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.started_ahead, self.now, self.age, self.visited = False, None, 0, set()
        if self.advanced and (saved_starts := sorted(self.folder.glob("*.json"))):
            weights = self.folder / "weights"
            weights = json.loads(weights.read_text()) if weights.exists() else {}
            p = np.array([weights.get(g.stem, 0.0) for g in saved_starts])
            p = p / p.sum() if p.any() else np.full(len(p), 1 / len(p))
            chosen = saved_starts[self.env.unwrapped.np_random.choice(len(saved_starts), p=p)]
            start_options = json.loads(chosen.read_text())
            self.started_ahead, self.age, self.now = True, start_options.pop("age"), chosen.stem.split("-")[0]
            obs, info = self.env.reset(options=start_options | {"hour_steps": self.age})
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        if (info["day"], info["hour"]) in self.hours and not info["expelled"]:
            zone = zone_of(info)
            now = zone.split("-")[0]
            if now != self.now:
                self.now, self.age, self.visited = now, 0, set()
            if zone not in self.visited and self.age < self.TOO_LATE:
                self.visited.add(zone)
                self._save(zone, info)
            self.age += 1
        info["started_ahead"] = self.started_ahead
        return obs, r, terminated, truncated, info

    def _save(self, zone: str, info: dict) -> None:
        target = self.folder / f"{zone}.json"
        if target.exists():
            other = json.loads(target.read_text())
            if (other.get("obsequium", -1), -other["age"]) >= (info["obsequium"], -self.age):  # old ones do not include it
                return
        start_options = {
            "game": self.env.unwrapped.save(), "age": self.age, "obsequium": info["obsequium"],
            "last_phrase": info["last_phrase"], "parchment_read": info["parchment_read"],
        }
        write_atomic(target, json.dumps(start_options), self.number)


def zone_name(day: int, hour: int, floor: int, x: int, y: int) -> str:
    return f"{day}.{hour}-{floor}-{x}-{y}"


def zone_of(info: dict) -> str:
    return zone_name(info["day"], info["hour"], info["height"] // 11, info["x"] >> 3, info["y"] >> 3)


def write_atomic(target: Path, text: str, who: int | str) -> None:
    """Another process may be reading the same file."""
    temp = target.with_name(f"{target.name}.{who}.tmp")
    temp.write_text(text)
    temp.replace(target)


def make_with_starts(folder: Path, hours: list[tuple[int, int]], number: int, advanced: bool, clock: bool = False) -> gym.Env:
    return AdvancedStarts(make_game(clock), folder, hours, number, advanced)


class Curiosity(VecEnvWrapper):
    """+1/sqrt(n) the first time a game steps on a zone of 4x4 cells in each hour of the day.

    n is how many games of the whole training have already stepped on it. Nothing is paid after the
    expulsion order.
    """

    def __init__(self, venv: VecEnv, weight: float = 1.0) -> None:
        super().__init__(venv)
        self.weight = weight
        self.counts: collections.Counter = collections.Counter()
        self._seen: list[set] = [set() for _ in range(venv.num_envs)]

    def _reward(self, k: int, info: dict) -> float:
        if info["expelled"]:
            return 0.0
        zone = (info["day"], info["hour"], info["height"] // 11, info["x"] >> 2, info["y"] >> 2)
        if zone in self._seen[k]:
            return 0.0
        self._seen[k].add(zone)
        self.counts[zone] += 1
        return self.weight / math.sqrt(self.counts[zone])

    def reset(self):
        self._seen = [set() for _ in self._seen]
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, ends, infos = self.venv.step_wait()
        for k, info in enumerate(infos):
            info["curiosity"] = self._reward(k, info)
            rewards[k] += info["curiosity"]
            if ends[k]:
                info["zones"] = len(self._seen[k])
                self._seen[k] = set()
        return obs, rewards, ends, infos


def compact_dtype(dtype: np.dtype) -> np.dtype:
    """Half the memory for what is stored: observations are multiples of 1/255 and lose nothing useful."""
    return np.dtype(np.float16) if dtype == np.float32 else dtype


class Memory:
    """The best own games: those that advance furthest in the story and, among them, those with the highest `order`."""

    def __init__(self, capacity: int = 40) -> None:
        self.capacity, self.games, self.added = capacity, [], 0

    def add(self, progress: int, order: float, obs: dict, actions: np.ndarray, rewards: np.ndarray, gamma: float, key: str | None = None) -> None:
        """With `key`, only the best game of each key is kept."""
        if key is not None:
            if any(p[5] == key and p[:2] >= (progress, order) for p in self.games):
                return
            self.games = [p for p in self.games if p[5] != key]
        returns, g = np.zeros(len(rewards), np.float32), 0.0
        for t in range(len(rewards) - 1, -1, -1):
            g = float(rewards[t]) + gamma * g
            returns[t] = g
        self.games.append((progress, order, obs, actions, returns, key))
        self.games.sort(key=lambda p: p[:2], reverse=True)
        del self.games[self.capacity :]
        self.added += 1

    def leaders(self) -> int:
        """How many games get as far as the best one. They are the first in the list."""
        return sum(p[0] == self.games[0][0] for p in self.games)

    def sample(self, rng: np.random.Generator, n: int, device, focus: float = 0.0):
        """`n` random steps from all the games, but the fraction `focus` only from the leaders."""
        finals = np.cumsum([len(p[3]) for p in self.games])
        i = rng.integers(finals[-1], size=n)
        if focus:
            k = round(focus * n)
            i[:k] = rng.integers(finals[self.leaders() - 1], size=k)
        which = np.searchsorted(finals, i, side="right")
        step = i - np.concatenate(([0], finals[:-1]))[which]

        def join(piece) -> torch.Tensor:
            return torch.as_tensor(np.stack([piece(self.games[a])[b] for a, b in zip(which, step)]), device=device)

        obs = {c: join(lambda p, c=c: p[2][c]) for c in self.games[0][2]}
        return obs, join(lambda p: p[3]), join(lambda p: p[4])


class ImitatingPPO(PPO):
    """PPO that also repeats its own good games (self-imitation learning, Oh et al. 2018).

    It only imitates where things went better than the network expected. PPO learns the value on its
    own: otherwise imitation fades out before anything has been copied.
    """

    imitation_batches, imitation_batch_size = 8, 512
    focus = 0.0  # share of each batch taken only from the games that get furthest
    discovery = 0.0  # share of each batch taken from the discoveries
    segments = 0.0  # and share taken from the advances: the best advanced game of each starting zone

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        self.memory, self.discoveries, self.advances = Memory(capacity=25), Memory(), Memory(capacity=900)
        self.imitation_rng = np.random.default_rng(self.seed)
        self.used = 0.0

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "memory", "discoveries", "advances", "imitation_rng"]

    def train(self) -> None:
        super().train()
        if self.memory.games:
            self._imitate()

    def _batch(self):
        parts, left = [], self.imitation_batch_size
        for memory, share in ((self.discoveries, self.discovery), (self.advances, self.segments)):
            n = min(left, round(share * self.imitation_batch_size)) if memory.games else 0
            if n:
                parts.append(memory.sample(self.imitation_rng, n, self.device))
                left -= n
        if left:
            parts.append(self.memory.sample(self.imitation_rng, left, self.device, self.focus))
        obs, actions, returns = zip(*parts)
        return {c: torch.cat([o[c] for o in obs]) for c in obs[0]}, torch.cat(actions), torch.cat(returns)

    def _imitate(self) -> None:
        self.policy.set_training_mode(True)
        used_fractions = []
        for _ in range(self.imitation_batches):
            obs, actions, returns = self._batch()
            value, log_prob, _ = self.policy.evaluate_actions(obs, actions)
            improvement = (returns - value.flatten()).clamp(0, 1).detach()
            self.policy.optimizer.zero_grad(set_to_none=True)
            (-(log_prob * improvement).mean()).backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            used_fractions.append((improvement > 0).float().mean().item())
        self.used = float(np.mean(used_fractions))


class GameInProgress:
    """The steps of the game being played. It grows with the game: almost all end long before the maximum."""

    def __init__(self, sample: dict[str, np.ndarray]) -> None:
        self.steps, self.columns = 0, {c: np.empty((256, *a.shape), a.dtype) for c, a in sample.items()}

    def add(self, row: dict[str, np.ndarray]) -> None:
        if self.steps == len(self.columns["reward"]):
            self.columns = {c: np.concatenate((a, np.empty_like(a))) for c, a in self.columns.items()}
        for c, a in self.columns.items():
            a[self.steps] = row[c]
        self.steps += 1


class KeepGoodGames(BaseCallback):
    """Store in memory the games that advance in the story, up to their last advance.

    What they play afterwards, up to the last new zone, goes to the discoveries: there the best are those that earn the
    most curiosity soonest, so a place is not forgotten before it becomes useful for advancing.
    Games that started at an advanced hour and advance go separately, to the advances, only up to their first
    advance, and the shortest from each starting zone is kept: that way it imitates how to get there from anywhere, not always from the same place.
    """

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        self.in_play: list = [None] * n
        self.best: list = [None] * n  # (progress, steps up to that advance)
        self.origin: list = [None] * n  # zone where it started
        self.first_advance: list = [None] * n  # like `best`, but for its first advance

    def _on_step(self) -> bool:
        v = self.locals
        for k, info in enumerate(v["infos"]):
            row = {c: a[k].astype(compact_dtype(a.dtype)) for c, a in self.model._last_obs.items()} | {
                "action": np.int64(v["actions"][k]), "reward": np.float32(v["rewards"][k] - info["curiosity"]),
                "curiosity": np.float32(info["curiosity"]),
            }
            if self.in_play[k] is None:
                self.in_play[k] = GameInProgress(row)
            self.in_play[k].add(row)
            steps = self.in_play[k].steps
            if self.best[k] is None:
                self.best[k] = (info["progress"], 0)
                self.origin[k], self.first_advance[k] = zone_of(info), None
            elif info["progress"] > self.best[k][0]:
                self.first_advance[k] = self.first_advance[k] or (info["progress"], steps)
                self.best[k] = (info["progress"], steps)
            if v["dones"][k]:
                progress, until = self.best[k]
                play = self.in_play[k].columns
                if until and not info.get("started_ahead"):
                    self._add(self.model.memory, progress, -until, play, slice(until), play["reward"][:until])
                if until and info.get("started_ahead"):
                    reached, n = self.first_advance[k]
                    rewards = play["reward"][:n] + play["curiosity"][:n]
                    self._add(self.model.advances, reached, -n, play, slice(n), rewards, self.origin[k])
                gained = play["curiosity"][until:steps]
                gained = gained[: np.max(np.flatnonzero(gained), initial=-1) + 1]
                if len(gained):
                    i = slice(until, until + len(gained))
                    # Discounted: otherwise the winners are those that wander at random the longest.
                    order = float(gained @ self.model.gamma ** np.arange(len(gained)))
                    self._add(self.model.discoveries, progress, order, play, i, play["reward"][i] + gained)
                self.in_play[k] = self.best[k] = None
        return True

    def _add(
        self, memory: Memory, progress: int, order: float, play: dict[str, np.ndarray], i: slice, rewards: np.ndarray,
        key: str | None = None,
    ) -> None:
        obs = {c: play[c][i].copy() for c in self.model._last_obs}
        memory.add(progress, order, obs, play["action"][i].copy(), rewards, self.model.gamma, key)


def save(model: ImitatingPPO, curiosity: Curiosity, folder: Path) -> None:
    """Everything needed to resume. It is replaced atomically, in case it is interrupted halfway."""
    net = io.BytesIO()
    model.save(net)
    everything = {
        "net": net.getvalue(), "steps": model.num_timesteps, "memory": vars(model.memory),
        "discoveries": vars(model.discoveries), "advances": vars(model.advances),
        "imitation_rng": model.imitation_rng, "counts": curiosity.counts,
    }
    temp = folder / "latest.tmp"
    with temp.open("wb") as f:
        pickle.dump(everything, f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(folder / "latest.pkl")


def _up_to_first_advance(p: tuple, gamma: float) -> tuple:
    """Older advances ran up to the last one, and all of them started at sext on day 2."""
    _, _, obs, actions, returns, zone = p
    rewards = returns - gamma * np.concatenate((returns[1:], [0.0]))
    n = int(np.argmax(rewards > GENERAL.progress / 2)) + 1
    returns = returns[:n] - (returns[n] if n < len(returns) else 0.0) * gamma ** np.arange(n, 0, -1)
    return 11, -n, {c: a[:n].copy() for c, a in obs.items()}, actions[:n].copy(), returns.astype(np.float32), f"2.3-{zone}"


def restore(model: ImitatingPPO, curiosity: Curiosity, folder: Path) -> None:
    with (folder / "latest.pkl").open("rb") as f:
        everything = pickle.load(f)
    model.set_parameters(io.BytesIO(everything["net"]), device=model.device)
    model.num_timesteps, model.imitation_rng = everything["steps"], everything["imitation_rng"]
    for memory, name in ((model.memory, "memory"), (model.discoveries, "discoveries"), (model.advances, "advances")):
        saved = everything.get(name, {"games": [], "added": 0})
        memory.games, memory.added = saved["games"], saved["added"]  # not the capacity: the code decides that
    # They used to be sorted without discount. The return of the first step is close enough.
    model.discoveries.games = [(p[0], min(p[1], float(p[4][0])), *p[2:]) for p in model.discoveries.games]
    for memory in (model.memory, model.discoveries):
        memory.games = [(*p[:5], None) for p in memory.games]  # there used to be no key
    for memory in (model.memory, model.discoveries, model.advances):
        memory.games = [
            (*p[:2], {c: a.astype(compact_dtype(a.dtype)) for c, a in p[2].items()}, *p[3:]) for p in memory.games
        ]
    model.advances.games = [p if "." in p[5] else _up_to_first_advance(p, model.gamma) for p in model.advances.games]
    model.advances.games.sort(key=lambda p: p[:2], reverse=True)
    model.discoveries.games.sort(key=lambda p: p[:2], reverse=True)
    curiosity.counts = everything["counts"]


class StartWeights(BaseCallback):
    """Tell the advanced games how likely they should be to start in each zone.

    Part of it comes from how rarely the zone is visited. The rest, `curriculum`, from how uncertain it is to advance
    when starting there: neither the mastered zones nor the hopeless ones teach much.
    """

    DECAY = 0.95  # weight of each earlier attempt: the network changes and old results stop being valid

    def __init__(self, curiosity: Curiosity, folder: Path, hours: list[tuple[int, int]], curriculum: float) -> None:
        super().__init__()
        self.curiosity, self.folder, self.hours, self.curriculum = curiosity, folder, set(hours), curriculum
        self.started: dict[int, tuple[str, int]] = {}  # for each advanced game being played: zone and progress
        self.attempts: dict[str, tuple[float, float]] = {}  # for each zone: advances and attempts

    def _on_step(self) -> bool:
        for k, (done, info) in enumerate(zip(self.locals["dones"], self.locals["infos"])):
            if info["started_ahead"] and k not in self.started:
                self.started[k] = zone_of(info), info["progress"]
            if done and k in self.started:
                zone, before = self.started.pop(k)
                advances, attempts = self.attempts.get(zone, (0.0, 0.0))
                self.attempts[zone] = advances * self.DECAY + (info["progress"] > before), attempts * self.DECAY + 1
        return True

    def _uncertainty(self, zone: str) -> float:
        advances, attempts = self.attempts.get(zone, (0.0, 0.0))
        p = (advances + 0.5) / (attempts + 1)  # without attempts, the maximum
        return p * (1 - p)

    def _on_rollout_start(self) -> None:
        visits: dict[str, int] = {}
        for (day, hour, floor, x, y), n in self.curiosity.counts.items():
            if (day, hour) in self.hours:
                zone = zone_name(day, hour, floor, x >> 1, y >> 1)  # curiosity zones are 4x4
                visits[zone] = max(visits.get(zone, 0), n)
        zones = [g.stem for g in self.folder.glob("*.json")]
        if not zones:
            return
        rare = np.array([1 / math.sqrt(1 + visits.get(z, 0)) for z in zones])
        uncertain = np.array([self._uncertainty(z) for z in zones])
        hours_of = np.array([z.split("-")[0] for z in zones])
        weights = np.zeros(len(zones))
        for hour in set(hours_of):  # evenly split between the hours reached so far
            m = hours_of == hour
            weights[m] = (1 - self.curriculum) * rare[m] / rare[m].sum() + self.curriculum * uncertain[m] / uncertain[m].sum()
        weights /= weights.sum()
        write_atomic(self.folder / "weights", json.dumps(dict(zip(zones, weights))), "main")


class TrainingLog(BaseCallback):
    """Write a line every `every` steps and save the training every `save_every`."""

    def __init__(self, curiosity: Curiosity, folder: Path, every: int = 200_000, save_every: int = 500_000) -> None:
        super().__init__()
        self.curiosity, self.folder, self.every, self.save_every = curiosity, folder, every, save_every

    def _on_training_start(self) -> None:
        self.finals: collections.deque = collections.deque(maxlen=50)  # full games only
        self.ahead_games: collections.deque = collections.deque(maxlen=50)  # progress of the others
        self.hours: collections.Counter = collections.Counter()
        self.t0, self.steps0, self.earned, self.masses = time.time(), self.num_timesteps, 0.0, 0
        self.next_log = (self.num_timesteps // self.every + 1) * self.every
        self.next_save = (self.num_timesteps // self.save_every + 1) * self.save_every

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            self.earned += info["curiosity"]
            if not info["expelled"]:
                self.hours[info["day"], info["hour"]] += 1
            if done and info.get("started_ahead"):
                self.ahead_games.append(info["progress"])
            elif done:
                self.masses += info["mass"]
                self.finals.append([info[c] for c in ("zones", "screens_visited", "progress", "obsequium")])
        if self.num_timesteps >= self.next_log:
            self.next_log += self.every
            self._write()
        return True

    def _on_rollout_start(self) -> None:
        # Here the network has already learned from everything played: the clean point to save.
        if self.num_timesteps >= self.next_save:
            self.next_save += self.save_every
            save(self.model, self.curiosity, self.folder)
            self.model.save(self.folder / f"{self.num_timesteps}.zip")

    def _write(self) -> None:
        rate = (self.num_timesteps - self.steps0) / (time.time() - self.t0)
        averages = np.mean(self.finals, axis=0) if self.finals else [math.nan] * 4
        day, hour = max(self.hours, default=(1, 0))
        memory = self.model.memory
        line = (
            f"{self.num_timesteps:>11,} steps  {rate:6,.0f}/s"
            f" | last 50: zones {averages[0]:.0f} rooms {averages[1]:.1f} progress {averages[2]:.2f} obsequium {averages[3]:.0f}"
            f" | furthest: day {day} hour {hour} ({self.hours[day, hour]:,} steps), masses {self.masses}"
            f" | curiosity {self.earned:.0f}, zones {len(self.curiosity.counts)}"
            f" | memory {len(memory.games)}, "
            + (f"best {memory.games[0][0]} ({memory.leaders()} games)" if memory.games else "best -")
            + (f", discovery {discoveries[0][1]:.1f} to {discoveries[-1][1]:.1f}" if (discoveries := self.model.discoveries.games) else "")
            + (f" | advanced starts: progress {np.mean(self.ahead_games):.2f}, best {max(self.ahead_games)}, advancing from {len(self.model.advances.games)} zones" if self.ahead_games else "")
        )
        self.earned = 0.0
        print(line, flush=True)
        with (self.folder / "log.txt").open("a") as f:
            f.write(line + "\n")


def make_training(
    games: int, seed: int, device: str, rollout: int = 8192, focus: float = 0.0, entropy: float = 0.02,
    discovery: float = 0.0, starts: tuple[Path, list[tuple[int, int]], float] | None = None,
    segments: float = 0.0, rate: float = 3e-4, neurons: int = 64, curiosity: float = 1.0, clock: bool = False,
) -> tuple[Curiosity, ImitatingPPO]:
    if rollout % games:
        raise SystemExit(f"--rollout ({rollout}) must be a multiple of --games ({games})")
    makers, fields = [functools.partial(make_game, clock)] * games, FIELDS
    if starts:
        saved_starts, hours, share = starts
        num_advanced = round(share * games)
        makers = [functools.partial(make_with_starts, saved_starts, hours, k, k < num_advanced, clock) for k in range(games)]
        fields = (*FIELDS, "started_ahead")
    env = Curiosity(ParallelGames(makers, fields), curiosity)
    # The total rollout does not depend on the number of games: the network learns just as often.
    model = ImitatingPPO(
        "MultiInputPolicy", env, n_steps=rollout // games, batch_size=1024, n_epochs=6, learning_rate=rate,
        gamma=0.997, ent_coef=entropy, seed=seed, device=device,
        policy_kwargs={"net_arch": {"pi": [neurons] * 2, "vf": [neurons] * 2}},
    )
    model.focus, model.discovery, model.segments = focus, discovery, segments
    return env, model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--games", type=int, default=8, help="games at once, one per process")
    p.add_argument("--steps", type=int, default=10_000_000, help="total steps, including those already done")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    p.add_argument("--threads", type=int, default=1, help="torch threads on the CPU")
    p.add_argument("--rollout", type=int, default=8192, help="steps between updates, adding up all the games")
    p.add_argument("--focus", type=float, default=0.0, help="from 0 to 1: share of the imitation taken only from the games that get furthest")
    p.add_argument("--entropy", type=float, default=0.02, help="how hard the network is pushed to try different actions")
    p.add_argument("--rate", type=float, default=3e-4, help="how much the network changes in each update (learning rate)")
    p.add_argument("--neurons", type=int, default=64, help="per layer. To change it in a trained network, use copy_network.py")
    p.add_argument("--clock", action="store_true", help="the network sees how long the current hour has lasted. To give it to a trained one, use add_clock.py")
    p.add_argument("--curiosity", type=float, default=1.0, help="weight of the reward for stepping on rarely seen zones. 0 removes it")
    p.add_argument("--discovery", type=float, default=0.0, help="from 0 to 1: share of the imitation taken from the games that step on the most new zones after their last advance")
    p.add_argument("--start", type=int, nargs="+", metavar="DAY HOUR", help="some of the games start there, in zones other games have reached. Sext is 3. Accepts several pairs")
    p.add_argument("--start-share", type=float, default=0.5, help="with --start, share of the games")
    p.add_argument("--curriculum", type=float, default=0.0, help="from 0 to 1: with --start, how much the zone is chosen by how uncertain it is to advance from it")
    p.add_argument("--segments", type=float, default=0.0, help="from 0 to 1: with --start, share of the imitation taken from the games that advance, spread over starting zones")
    p.add_argument("--folder", type=Path, default=Path("models"))
    p.add_argument("--resume", action="store_true", help="continue from the last save")
    a = p.parse_args()

    folder = a.folder / a.name
    latest = folder / "latest.pkl"
    if latest.exists() and not a.resume:
        raise SystemExit(f"There is already a training in {folder}. Use --resume or change --name.")
    if a.resume and not latest.exists():
        raise SystemExit(f"Nothing to resume in {folder}")
    folder.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(a.threads)
    starts = None
    if a.start:
        (folder / "starts").mkdir(exist_ok=True)
        starts = (folder.resolve() / "starts", list(zip(a.start[::2], a.start[1::2], strict=True)), a.start_share)
    env, model = make_training(a.games, a.seed, a.device, a.rollout, a.focus, a.entropy, a.discovery, starts, a.segments, a.rate, a.neurons, a.curiosity, a.clock)
    try:
        if a.resume:
            restore(model, env, folder)
            if games := model.memory.games:
                steps, n = [len(p[3]) for p in games], model.memory.leaders()
                share = sum(steps[:n]) / sum(steps)
                print(
                    f"Resuming from {model.num_timesteps:,} steps. In memory, {n} of {len(games)} games reach"
                    f" progress {games[0][0]}: they are {a.focus + (1 - a.focus) * share:.0%} of the imitation"
                    f" ({share:.0%} without focus)", flush=True,
                )
        model.learn(
            a.steps - model.num_timesteps, reset_num_timesteps=False,
            callback=[KeepGoodGames(), TrainingLog(env, folder), *([StartWeights(env, *starts[:2], a.curriculum)] if starts else [])],
        )
        save(model, env, folder)
        model.save(folder / "final.zip")
        print(f"Finished: {folder / 'final.zip'}")
    except KeyboardInterrupt:
        # Halfway through a rollout the network and the memory are consistent: only what was played since the last update is lost.
        save(model, env, folder)
        print(f"\nStopped at {model.num_timesteps:,} steps. To continue, repeat the command with --resume.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
