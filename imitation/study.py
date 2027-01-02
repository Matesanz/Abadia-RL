"""The student learns to do what the guide would do (imitation, not reinforcement).

    uv run imitation/study.py models/guide/1.pt models/guide/0.npz models/guide/1.npz --init-from models/guide/0.pt

With `file.npz:0.5` only half of its games are used.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import student
import torch
import torch.nn.functional as F
from abbey_map import STUCK
from guide import FORWARD, NOOP

BATCH = 4096
HELD_OUT = 60_000  # moves from games it does not study, to measure how often it is right


def read(file: str, device: str) -> tuple:
    path, _, share = file.partition(":")
    d = np.load(path)
    n, e = d["n"], d["e"]
    keep = (n * 2654435761 % 1000) < 1000 * float(share or 1)
    x, y, h = [np.rint(e[:, k].astype(float) * 255).astype(int) for k in range(3)]
    pose = ((x * 256 + y) * 256 + h) * 4 + e[:, 3:7].argmax(1)
    stuck = [((x * 256 + y) * 256 + h) * 4 + o for x, y, h, o in STUCK]
    keep &= ~((d["a"] == FORWARD) & np.isin(pose, stuck))  # pushing where there is no way through is not taught
    print(path, len(n), "->", int(keep.sum()))
    keep = np.flatnonzero(keep)
    cells, state = (torch.as_tensor(v[keep], device=device) for v in (d["c"], e[:, : student.WITHOUT_CLOCK]))
    return cells, state, d["a"][keep], d["m"][keep], n[keep]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", type=Path, help=".pt network")
    p.add_argument("data", nargs="+", help="what collect.py recorded")
    p.add_argument("--init-from", help=".pt network to continue from; otherwise, from scratch")
    p.add_argument("--minutes", type=float, default=7)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    dev = args.device
    torch.manual_seed(0)

    parts = list(zip(*(read(f, dev) for f in args.data)))
    cells, state = torch.cat(parts[0]), torch.cat(parts[1])
    move, day_hour, game = (np.concatenate(v) for v in parts[2:])
    del parts
    held_out = game % 20 == 7
    study_idx, exam_idx = np.flatnonzero(~held_out), np.flatnonzero(held_out)[:HELD_OUT]
    # each hour weighs about the same, even if some involve a lot of standing still
    hour_counts = np.bincount(day_hour.astype(int), minlength=64)
    weight = (np.where(move == NOOP, 0.35, 1.0) / np.sqrt(hour_counts[day_hour]))[study_idx]
    cumulative = torch.as_tensor(np.cumsum(weight) / weight.sum(), device=dev)
    study_idx = torch.as_tensor(study_idx, device=dev)
    target = torch.as_tensor(move.astype(np.int64), device=dev)

    net = student.load(args.init_from, dev) if args.init_from else student.make().to(dev)
    if net.observation_space["state"].shape[0] != student.WITHOUT_CLOCK:
        p.error("the --init-from network sees the clock, and here it is taught without it")
    net.train()
    opt = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=1e-4)

    def logits(i: torch.Tensor) -> torch.Tensor:
        return net.get_distribution({"cells": cells[i], "state": state[i].float()}).distribution.logits

    t0 = time.time()
    steps = 0
    while (elapsed := (time.time() - t0) / 60 / args.minutes) < 1:
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, steps / 300) * (0.5 + 0.5 * np.cos(np.pi * elapsed)) + 1e-6
        draws = torch.rand(BATCH, device=dev, dtype=torch.float64)
        i = study_idx[torch.searchsorted(cumulative, draws).clamp(max=len(study_idx) - 1)]
        with torch.amp.autocast(torch.device(dev).type, dtype=torch.bfloat16):
            error = F.cross_entropy(logits(i).float(), target[i], label_smoothing=0.01)
        opt.zero_grad()
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        steps += 1

    net.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, args.output)
    print(f"{args.output}: {len(move)} moves, {steps} steps", end="")
    if len(exam_idx):
        with torch.no_grad():
            pieces = torch.as_tensor(exam_idx, device=dev).split(8192)
            correct = torch.cat([logits(i).argmax(1) == target[i] for i in pieces]).float().mean()
        print(f", gets {correct:.1%} of the held-out ones right", end="")
    print()
