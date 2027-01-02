"""Train several networks at once that differ only in the seed, and compare them at the end.

    uv run examples/multi_seed.py --name test --seeds 1 2 3 4 --games 64

With --init-from, they all start as copies of an earlier training, which is left untouched. --steps is the
total, including the steps it already had:

    uv run examples/multi_seed.py --name gen2 --init-from models/test-s2 --seeds 1 2 3 4 --steps 20000000

Stop it with Ctrl+C and continue later by adding --resume to the same command.
"""

import argparse
import contextlib
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import torch
from evaluate import evaluate


def relay(process: subprocess.Popen, name: str) -> None:
    for line in process.stdout:
        with contextlib.suppress(OSError):  # if the terminal was closed, keep reading
            print(f"[{name}] {line}", end="", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", required=True, help="each network is saved in models/<name>-s<seed>")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--games", type=int, default=64, help="games at once for each network")
    p.add_argument("--steps", type=int, default=10_000_000, help="total steps for each network")
    p.add_argument("--threads", type=int, default=1, help="torch threads for each network")
    p.add_argument("--focus", type=float, nargs="+", default=[0.0], help="with several values, train each seed with each one")
    p.add_argument("--entropy", type=float, nargs="+", default=[0.02], help="same: train each seed with each value")
    p.add_argument("--rate", type=float, default=3e-4, help="how much each network changes in each update (learning rate)")
    p.add_argument("--clock", action="store_true", help="the networks see how long the current hour has lasted. To give it to a trained one, use add_clock.py")
    p.add_argument("--curiosity", type=float, default=1.0, help="weight of the reward for stepping on rarely seen zones. 0 removes it")
    p.add_argument("--device", default="cpu", help="cpu or cuda. With more than 64 neurons cuda pays off")
    p.add_argument("--neurons", type=int, default=64, help="per layer, in all the networks")
    p.add_argument("--discovery", type=float, nargs="+", default=[0.0], help="same: train each seed with each value")
    p.add_argument("--start", type=int, nargs="+", metavar="DAY HOUR", help="some of the games start there. Sext is 3. Accepts several pairs")
    p.add_argument("--start-share", type=float, default=0.5, help="with --start, share of the games")
    p.add_argument("--curriculum", type=float, nargs="+", default=[0.0], help="same: train each seed with each value")
    p.add_argument("--segments", type=float, default=0.0, help="with --start, share of the imitation taken from the games that advance, by starting zone")
    p.add_argument("--folder", type=Path, default=Path("models"))
    p.add_argument("--init-from", type=Path, help="folder of a training to start from")
    p.add_argument("--resume", action="store_true", help="continue from the last save")
    a = p.parse_args()

    nets = {
        f"{a.name}{f'-f{focus * 100:.0f}' if len(a.focus) > 1 else ''}{f'-e{e * 100:g}' if len(a.entropy) > 1 else ''}"
        f"{f'-d{d * 100:.0f}' if len(a.discovery) > 1 else ''}{f'-c{c * 100:.0f}' if len(a.curriculum) > 1 else ''}-s{s}": (s, focus, e, d, c)
        for focus in a.focus for e in a.entropy for d in a.discovery for c in a.curriculum for s in a.seeds
    }
    begun = [n for n in nets if (a.folder / n / "latest.pkl").exists()]
    if begun and not a.resume:
        raise SystemExit(f"Already present: {', '.join(begun)}. Use --resume or change --name.")
    if a.init_from and not (a.init_from / "latest.pkl").exists():
        raise SystemExit(f"There is no training in {a.init_from}")
    if a.init_from:
        for name in nets.keys() - set(begun):
            (a.folder / name).mkdir(parents=True, exist_ok=True)
            (a.folder / name / "origin.txt").write_text(f"{a.init_from}\n")
            shutil.copy2(a.init_from / "latest.pkl", a.folder / name / "latest.pkl")
        begun = list(nets)

    processes = {}
    for name, (seed, focus, entropy, discovery, curriculum) in nets.items():
        command = [
            sys.executable, str(Path(__file__).with_name("train_curiosity.py")), "--name", name,
            "--seed", str(seed), "--games", str(a.games), "--steps", str(a.steps),
            "--threads", str(a.threads), "--focus", str(focus), "--entropy", str(entropy), "--discovery", str(discovery), "--rate", str(a.rate), "--curiosity", str(a.curiosity), *(["--clock"] if a.clock else []), "--neurons", str(a.neurons), "--device", a.device, "--curriculum", str(curriculum),
            "--folder", str(a.folder), *(["--resume"] if name in begun else []),
            *(["--start", *map(str, a.start), "--start-share", str(a.start_share), "--segments", str(a.segments)] if a.start else []),
        ]
        processes[name] = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True,  # so Ctrl+C reaches them only once, from here
        )
    readers = [threading.Thread(target=relay, args=(p, n)) for n, p in processes.items()]
    for h in readers:
        h.start()

    stopped = False

    def stop(*_) -> None:
        nonlocal stopped
        if not stopped:
            stopped = True
            for process in processes.values():
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
            with contextlib.suppress(OSError):
                print("\nStopping and saving...", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # the last one, when the terminal is closed
        signal.signal(sig, stop)
    for process in processes.values():
        process.wait()
    for h in readers:
        h.join()
    if stopped:
        raise SystemExit("Stopped. To continue, repeat the command with --resume.")

    print("\nResults")
    torch.set_num_threads(1)
    for name, process in processes.items():
        if process.returncode:
            print(f"{name}: failed, see its error above")
        else:
            print(f"{name}: {evaluate(a.folder / name / 'final.zip', 60)}", flush=True)


if __name__ == "__main__":
    main()
