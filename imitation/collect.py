"""Full games that record what the guide does, for the student to study.

    uv run imitation/collect.py models/guide/0.npz                          # only the guide plays
    uv run imitation/collect.py models/guide/1.npz --student models/guide/0.pt

With --student, it plays at times and the guide takes the game over from wherever it leaves it (DAgger, Ross et al. 2011):
that way it also learns to get out of the trouble it gets into. Only the guide's moves are recorded.
"""

import argparse
import collections
import multiprocessing as mp
import signal
import time
import traceback
from pathlib import Path

import game
import numpy as np
import student
import torch
from guide import FORWARD, LEFT, NOOP, RIGHT, GameOver, Guide

TURN = 10, 150  # moves of the guide before handing over
# From which hour (day and hour) the student may play. Until then only the guide, to practice the end as well.
STARTS_AT = (14, 14, 24, 24, 30, 34, 34, 42, 50, 52, 54, 70)
NET = None


class TurnTaken(Exception):
    """The student has played: the guide has to think again from wherever it is."""


class CoachingGuide(Guide):
    def __init__(self, obs: dict, i: dict, seed: int, net, args) -> None:
        super().__init__(i, seed)
        self.obs, self.net, self.args = obs, net, args
        self.turn_rng = np.random.default_rng(seed)
        self.notes = []
        self.student_moves = self.stuck_steps = 0
        self.starts_at = STARTS_AT[int(self.turn_rng.integers(len(STARTS_AT)))]
        self._begin_turn()

    def _begin_turn(self) -> None:
        self.left = int(self.turn_rng.integers(*TURN)) if self.net is not None else float("inf")

    def _move(self, a: int) -> None:
        self.obs, _, te, co, self.i = game.E.step(int(a))
        self.record(a, te or co)

    def _student_plays(self) -> None:
        share = self.args.share
        still = 0
        for _ in range(int(self.turn_rng.exponential(sum(TURN) / 2 * share / max(1e-6, 1 - share))) + 1):
            before = self.where()
            a = student.choose(self.net, self.obs, self.args.temperature)
            self._move(a)
            self.student_moves += 1
            still = still + 1 if a in (FORWARD, LEFT, RIGHT) and before == self.where() else 0
        self.stuck_steps = min(still, 40)

    def act(self, a: int, is_example: bool = True) -> None:
        self.left -= 1
        if self.left < 0 and self.i["day"] * 10 + self.i["hour"] >= self.starts_at:
            self._student_plays()
            self._begin_turn()
            raise TurnTaken
        if is_example:
            note = self.obs["cells"], self.obs["state"].astype(np.float16), a, self.i["day"] * 7 + self.i["hour"]
            # if it had been left pushing against something, the correction counts as many times as the steps it was stuck
            self.notes += [note] * (1 + (self.stuck_steps if a != NOOP else 0))
            self.stuck_steps = 0
        self._move(a)

    def play_hour(self) -> None:
        try:
            super().play_hour()
        except TurnTaken:
            pass


def _open(path: str | None) -> None:
    global NET
    game.open_game()
    NET = student.load(path) if path else None


def _timed_out(*_) -> None:
    raise GameOver("timed out")


def _game(task: tuple) -> tuple:
    seed, args = task
    signal.signal(signal.SIGALRM, _timed_out)
    signal.alarm(args.limit)
    try:
        torch.manual_seed(seed)
        obs, i = game.E.reset(seed=seed)
        guide = CoachingGuide(obs, i, seed, NET, args)
        ending = guide.play()
        signal.alarm(0)
        cells, states, moves, day_hours = zip(*guide.notes)
        data = dict(
            c=np.stack(cells).astype(np.int8),
            e=np.stack(states),
            a=np.array(moves, np.int8),
            m=np.array(day_hours, np.int8),
            n=np.full(len(moves), seed),
            won=np.full(len(moves), ending == "WON"),
        )
        return (ending, *guide.day_hour()), len(guide.moves), guide.student_moves, data
    except Exception:  # one broken game does not stop the others
        signal.alarm(0)
        return seed, traceback.format_exc()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", type=Path, help=".npz file")
    p.add_argument("--student", help=".pt network that plays at times")
    p.add_argument("--games", type=int, default=90)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--share", type=float, default=0.5, help="share of the time the student plays")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--limit", type=int, default=300, help="maximum seconds per game")
    args = p.parse_args()
    t0 = time.time()
    games = []
    with mp.Pool(game.PROCESSES, _open, (args.student,)) as pool:
        tasks = [(args.seed + k, args) for k in range(args.games)]
        for r in pool.imap_unordered(_game, tasks, chunksize=1):
            if len(r) == 2:
                print("FAILED", *r, flush=True)
            else:
                games.append(r)
    finals = collections.Counter(r[0] for r in games)
    wins = sum(n for (ending, *_), n in finals.items() if ending == "WON")
    print(f"{args.output}: {wins} won out of {args.games} in {time.time() - t0:.0f} s", end=" | ")
    print(f"student moves {sum(r[2] for r in games) / sum(r[1] for r in games):.0%}", end=" | ")
    print("the others:", {f"{f} {d}.{h}": n for (f, d, h), n in finals.most_common() if f != "WON"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **{k: np.concatenate([r[3][k] for r in games]) for k in games[0][3]})
