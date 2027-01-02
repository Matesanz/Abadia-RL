"""Many games at once for Stable-Baselines3, without moving data around being the bottleneck.

SubprocVecEnv serializes the observation and the `info` of each game at every step, and that costs
more than the game itself. Here the processes write to shared memory and only signal each other.
"""

from __future__ import annotations

import multiprocessing as mp
import signal
import traceback
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

STEP, RESET, CLOSE = 0, 1, 2
CHECK_EVERY = 5.0  # how many seconds to wait before checking whether a process has died


def _dict_space(space: spaces.Space) -> dict[str, spaces.Box]:
    if not isinstance(space, spaces.Dict):
        raise TypeError("ParallelGames needs an observer with a Dict space, such as VisibleObserver")
    return dict(space.spaces)


def _allocate(ctx, shape: tuple[int, ...], dtype) -> tuple[Any, tuple[int, ...], str]:
    dtype = np.dtype(dtype)
    return ctx.RawArray("b", int(np.prod(shape)) * dtype.itemsize), shape, dtype.str


def _view(allocation) -> np.ndarray:
    memory, shape, dtype = allocation
    return np.frombuffer(memory, dtype=dtype).reshape(shape)


def _game(k: int, make, fields: tuple[str, ...], allocations, command, go, ready, errors) -> None:
    """Loop of one process: one game."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the parent, which closes the others
    parent = mp.parent_process()
    try:
        env = make()
        obs = {c: _view(r)[k] for c, r in allocations["obs"].items()}
        final = {c: _view(r)[k] for c, r in allocations["final"].items()}
        actions, rewards, ends, data, seeds = (
            _view(allocations[c]) for c in ("actions", "rewards", "ends", "data", "seeds")
        )

        def write(target, values) -> None:
            for c, v in values.items():
                target[c][...] = v

        while True:
            while not go.acquire(timeout=CHECK_EVERY):
                if not parent.is_alive():  # it was killed: do not wait forever
                    return
            if command.value == CLOSE:
                break
            if command.value == RESET:
                o, _ = env.reset(seed=None if seeds[k] < 0 else int(seeds[k]))
                write(obs, o)
            else:
                o, rewards[k], terminated, truncated, info = env.step(int(actions[k]))
                ends[k] = terminated, truncated
                data[k] = [info[c] for c in fields]
                if terminated or truncated:
                    write(final, o)
                    o, _ = env.reset()
                write(obs, o)
            ready.release()
        env.close()
    except BaseException:
        errors.put((k, traceback.format_exc()))
        ready.release()


class ParallelGames(VecEnv):
    """One game per process, communicating through shared memory.

    `make` are functions without arguments that return the environment. Only the `fields` of `info`
    come through, and they must be numbers; that way nothing unused is copied.
    """

    def __init__(self, make: Sequence[Callable[[], gym.Env]], fields: Sequence[str]) -> None:
        n = len(make)
        # With fork the children would inherit torch's threads half-initialized.
        ctx = mp.get_context("forkserver")
        # The children share the libraries already loaded: 30 MB per game instead of 300.
        ctx.set_forkserver_preload(["abadia_rl.parallel"])
        space, actions = _spaces(ctx, make[0])
        self._boxes = _dict_space(space)
        self.fields = tuple(fields)
        allocations = {
            **{b: {c: _allocate(ctx, (n, *e.shape), e.dtype) for c, e in self._boxes.items()} for b in ("obs", "final")},
            "actions": _allocate(ctx, (n,), np.int64),
            "rewards": _allocate(ctx, (n,), np.float32),
            "ends": _allocate(ctx, (n, 2), np.bool_),
            "data": _allocate(ctx, (n, len(self.fields)), np.int32),
            "seeds": _allocate(ctx, (n,), np.int64),
        }
        self._obs = {c: _view(r) for c, r in allocations["obs"].items()}
        self._final = {c: _view(r) for c, r in allocations["final"].items()}
        self._actions, self._rewards, self._ends, self._data, self._seed_values = (
            _view(allocations[c]) for c in ("actions", "rewards", "ends", "data", "seeds")
        )
        self._command = ctx.RawValue("i", RESET)
        self._go = [ctx.Semaphore(0) for _ in range(n)]
        self._ready = ctx.Semaphore(0)
        self._errors = ctx.SimpleQueue()
        self._closed = False
        self._processes = [
            ctx.Process(
                target=_game, daemon=True,
                args=(k, _Factory(f), self.fields, allocations, self._command, self._go[k],
                      self._ready, self._errors),
            )
            for k, f in enumerate(make)
        ]
        for p in self._processes:
            p.start()
        super().__init__(n, space, actions)

    def _send(self, command: int) -> None:
        self._command.value = command
        for s in self._go:
            s.release()

    def _wait(self) -> None:
        for _ in range(self.num_envs):
            while not self._ready.acquire(timeout=CHECK_EVERY):
                dead = [k for k, p in enumerate(self._processes) if not p.is_alive()]
                if dead and self._errors.empty():
                    raise RuntimeError(f"The processes of these games closed unexpectedly: {dead}")
        if not self._errors.empty():
            k, text = self._errors.get()
            raise RuntimeError(f"Game failed: {k}:\n{text}")

    def _copy_obs(self) -> dict[str, np.ndarray]:
        return {c: v.copy() for c, v in self._obs.items()}

    def reset(self) -> dict[str, np.ndarray]:
        self._seed_values[:] = [-1 if s is None else s for s in self._seeds]  # those set by seed()
        self._reset_seeds()
        self._send(RESET)
        self._wait()
        return self._copy_obs()

    def step_async(self, actions: np.ndarray) -> None:
        self._actions[:] = actions
        self._send(STEP)

    def step_wait(self):
        self._wait()
        infos = [dict(zip(self.fields, row)) for row in self._data.tolist()]
        ends = self._ends.any(axis=1)
        for k in np.flatnonzero(ends):
            terminated, truncated = self._ends[k]
            infos[k]["TimeLimit.truncated"] = bool(truncated and not terminated)
            infos[k]["terminal_observation"] = {c: v[k].copy() for c, v in self._final.items()}
        return self._copy_obs(), self._rewards.copy(), ends, infos

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._send(CLOSE)
        for p in self._processes:
            p.join(timeout=CHECK_EVERY)
            if p.is_alive():
                p.terminate()

    # Required by the VecEnv interface and not needed here: the environments live in other processes.
    def get_attr(self, attr_name, indices=None):
        if attr_name == "render_mode":
            return [None] * len(list(self._get_indices(indices)))
        raise NotImplementedError(f"ParallelGames gives no access to {attr_name}")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("ParallelGames does not allow changing the environments")

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("ParallelGames does not allow calling the environments")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(list(self._get_indices(indices)))


class _Factory:
    """Send the function with cloudpickle, to support lambdas and closures."""

    def __init__(self, f: Callable[[], gym.Env]) -> None:
        self.f = f

    def __call__(self) -> gym.Env:
        return self.f()

    def __getstate__(self) -> bytes:
        import cloudpickle

        return cloudpickle.dumps(self.f)

    def __setstate__(self, data: bytes) -> None:
        import pickle

        self.f = pickle.loads(data)


def _read_spaces(make, output) -> None:
    try:
        env = make()
        output.send((env.observation_space, env.action_space))
        env.close()
    except BaseException:
        output.send(traceback.format_exc())


def _spaces(ctx, make) -> tuple[spaces.Space, spaces.Space]:
    """The spaces are read in another process, because in this one it would open a game."""
    here, there = ctx.Pipe()
    p = ctx.Process(target=_read_spaces, args=(_Factory(make), there), daemon=True)
    p.start()
    there.close()
    try:
        r = here.recv()
    except EOFError:
        raise RuntimeError("Could not open a game: its process closed unexpectedly") from None
    p.join()
    if isinstance(r, str):
        raise RuntimeError(f"Could not open a game:\n{r}")
    return r
