# La Abadía del Crimen RL

[Gymnasium](https://gymnasium.farama.org/) environment to play and train reinforcement learning agents in La Abadía del Crimen (Opera Soft, 1987), the Spanish classic known in English as *The Abbey of Crime*.

The game runs inside the Python process, with no emulator or HTTP. It uses the [VigasocoSDL-AI](https://github.com/LaAbadIAdelCrimen/VigasocoSDL-AI) engine, which is downloaded and patched on installation.

## Install

You need Linux, Python 3.10 or later, git and a C++17 compiler.

```bash
pip install ".[train,dev]"
abadia-data   # downloads the original game data to ~/.cache/abadia-rl
pytest
```

With [uv](https://docs.astral.sh/uv/) this is enough. It also installs what is needed for training, with PyTorch for NVIDIA GPUs:

```bash
uv sync
uv run abadia-data
uv run pytest
```

If you already have the data, point `ABADIA_ROMS` to your `roms` folder (with `abadia/abadia.dsk`, `abadia/GraficosVGA` and `abadia/GraficosCPC` inside).

### If you used the repository when it was in Spanish

Everything was renamed: files, functions, options and the contents of saved models. To keep using networks and trainings from before, convert them once. The originals are left untouched:

```bash
uv run examples/convert_old_models.py modelos models
```

## Use

```python
import gymnasium as gym
import abadia_rl

env = gym.make("Abadia-v0", render_mode="rgb_array")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(abadia_rl.Action.FORWARD)
```

Only **one game per process** is possible, because the engine uses global variables. To play several at once use `SubprocVecEnv` or `AsyncVectorEnv`.

```bash
python examples/train_ppo.py --steps 1000000 --processes 8 --memory
python examples/speed.py --processes 4
```

## Train on your computer

First, measure how many games at once work best and whether the GPU helps. At the end it prints the fastest command for your computer:

```bash
uv run examples/benchmark_training.py
```

Then train with the values it gave you:

```bash
uv run examples/train_curiosity.py --name test --games 32 --steps 10000000
uv run examples/evaluate.py models/test/final.zip
```

- Ctrl+C stops it, and the same command with `--resume` continues from there. It also saves itself every 500,000 steps.
- `models/test/` holds the models and `log.txt`, with one line every 200,000 steps.
- `--games` changes the speed, not how often the network learns: it always does so every `--rollout` steps (8,192), adding up all the games.

Results vary a lot with the seed. To train several networks at once and compare them at the end:

```bash
uv run examples/multi_seed.py --name test --seeds 1 2 3 4 5 6 --games 64
```

To train by generations, pick the best network and make the next copies from it. Each one goes its own way and the original is left untouched. `--steps` is the total, including the steps it already had:

```bash
uv run examples/multi_seed.py --name gen2 --init-from models/test-s2 --seeds 1 2 3 4 5 6 --games 64 --steps 20000000
```

With `--focus 0 0.75` each seed is trained twice: once imitating all its good games equally, and once spending 75% of the imitation on those that get furthest. `--entropy 0.02 0.04` does the same with how hard the network is pushed to try different actions, and `--discovery 0 0.5` with how much it imitates what the games that stepped on the most new zones did after their last advance.

With `--start 2 3` half of the training games start at sext on day 2, in some zone the network itself has already reached, more often in the rarely visited ones. With `--start 2 3 2 5` they are split between sext and vespers. With `--curriculum 0.5` it also matters that the network sometimes advances from that zone and sometimes does not, and with `--segments 0.5` half of the imitation comes from the games that advance, spread over starting zones. Evaluation always starts from the beginning.

To continue with a larger network without starting from scratch, first teach it to copy the trained one and then start from it with the same neurons:

```bash
uv run examples/copy_network.py --init-from models/gen2-s1 --name gen2-s1-256 --neurons 256 --start 2 3
uv run examples/multi_seed.py --name gen3 --init-from models/gen2-s1-256 --neurons 256 --device cuda --seeds 1 2 --games 32 --steps 30000000
```

The copy can also bring together in a single network what several do best (`--teacher` and `--substitute`, explained in `copy_network.py --help`).

The network has no memory and does not know how long the current hour has lasted. With `--clock` it sees it; a trained network can be given the clock without changing how it plays:

```bash
uv run examples/add_clock.py --init-from models/gen3-s1 --name gen3-s1-clock --neurons 256
uv run examples/multi_seed.py --name gen4 --init-from models/gen3-s1-clock --neurons 256 --clock --seeds 1 2 --steps 40000000
```

To find out why a network misses the vespers mass: `uv run examples/why_mass.py models/gen2-s1/final.zip`.

Each network with 64 games takes up about 2 GB of memory. These trainings also stop with Ctrl+C and continue with `--resume`.

The reward is the general one from `train_curiosity.py`: advancing in the story, keeping the obsequium and not losing, plus curiosity for new zones and imitation of its own good games.

`abadia_rl.parallel.ParallelGames` replaces `SubprocVecEnv`: it gives exactly the same data, but through shared memory.

## Win the game by imitating a guide

Everything above learns on its own, by reinforcement. `imitation/` holds what has managed to finish the game, and it is something else: a hand-written guide, which knows the map and what to do at each hour, teaches a network that then plays alone and only with what it sees (`VisibleObserver`, without the clock).

```bash
uv run imitation/guide.py 20       # only the guide plays
imitation/rounds.sh 5              # trains the student, round by round
uv run imitation/measure_student.py models/guide/5.pt --games 180
uv run imitation/replay_wins.py models/wins/*.json
```

1. `guide.py` is the guide. It finds routes with the engine's walking rules (`abbey_map.py`) and the data in `hints/`: the ground heights of the abbey and three routes taken from earlier games.
2. `collect.py` records what the guide does in full games. From the second round on, the student plays at times and the guide corrects it from wherever it leaves the game (DAgger, Ross et al. 2011).
3. `study.py` teaches the network (`student.py`) to do the same as the guide. A GPU is advisable.
4. `measure_student.py` plays full games from the beginning with the network alone, and saves the ones it wins.

The guide alone wins 86 of 90 games. The best network wins 160 of 180 from the beginning, and 169 of another 180 different ones. Most of its losses are on day 5.

That network is not in the repository (it takes up 63 MB). It came out of several consecutive rounds while the guide was still being corrected, so `rounds.sh`, which starts from scratch with the finished guide, does not exactly repeat that training.

With `PROCESSES=6` in front of any of the commands it plays 6 games at once; the default is the number of cores minus two. Each round saves about 1 GB in `models/guide/`, and `study.py` loads all the rounds it is given onto the GPU: if they do not fit, `file.npz:0.5` takes half of the games.

## Actions and observations

They can be changed without touching the environment:

- **Actions** (`actions=`): by default, the 9 in `Action`: nothing, forward, turn to each side, move Adso, drop an object, Q+R, yes and no. Each one lasts 2 frames, the time Guillermo takes to advance one cell. A turn is always 90°.
- **Observations** (`observer=`): by default, `VisibleObserver`, explained below. `ImageObserver` gives the screen in grayscale. For another one, write a class with `space`, `needs_image` and `observe()`.
- **Rewards** (`rewards=`): the weights in `Rewards`: mission progress, obsequium, new screens, accompanying the abbot, listening to his welcome, failure and completion. When the abbot decides to expel Guillermo, the game also moves to the next hour; that advance is not paid and does not count in `info["progress"]`.

`VisibleObserver` gives only what a player can see:

- `cells`, two values per cell: the ground relative to Guillermo (level, one step up or down, or blocked) and who is on it (nobody, Adso or another character). It is a 15×15 window centered on Guillermo and rotated so that he always faces up. `VisibleObserver(window=21)` changes its size, and `window=None` is the whole room, 24×24 and not rotated.
- `state`, 169 numbers: Guillermo, the objects he and Adso carry, day, hour, obsequium, floor, the last phrase said, the Roman numeral on the parchment once read, and the characters and objects on the screen. The exact layout is in `observations.py`.

In the library, if Adso is not on the screen with the lamp, neither the room nor anyone is visible. With the lamp the whole room is given, although the game only lights a circle around Adso.

`info` carries more data than the observation, useful for measuring but not for playing.

`env.unwrapped.save()` returns the game as text, and `env.reset(options={"game": text})` starts from it.

### Names from the game

- **Guillermo** and **Adso** are the player's character and his novice. **Jorge** and **Severino** are monks.
- **Hours** are the canonical ones: night, prime, terce, sext, nones, vespers and compline, numbered 0 to 6.
- **Obsequium** is the obedience score, from 0 to 31. The game is lost when it runs out.

## How it is made

- `cpp/bridge.cpp`: runs the game loop in a coroutine that yields at every frame.
- `patches/engine.patch`: engine fixes. It corrects a mirror variable that was used uninitialized and two `assert` calls that closed the process while searching for routes, makes the Roman numeral of the mirror depend on the seed and not on the clock, and allows drawing to be enabled only when needed.
- `src/abadia_rl/`: the Python environment.

The engine is a third-party project written in Spanish, so its own names (`elJuego`, `laLogica`, `momentoDia`...) stay as they are wherever this code uses them.

## Credits and license

The engine is [VIGASOCO](https://github.com/luzbel/VigasocoSDL), by Manuel Abadía and the VIGASOCO Project Team, with the SDL port by Luzbel and the AI adaptation by the [AbadIA](https://github.com/LaAbadIAdelCrimen) project. Its license **only allows non-commercial use**, asks for the authors to be credited and forbids distributing it together with the game data. That is why neither the engine nor the data are in this repository.

La Abadía del Crimen was created by Paco Menéndez and Juan Delcán.
