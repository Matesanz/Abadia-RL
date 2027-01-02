import re
import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import abadia_rl  # noqa: F401
from abadia_rl import AbadiaEnv, Action, ImageObserver, VisibleObserver, data
from abadia_rl.environment import progress

try:
    data.check()
except FileNotFoundError as e:
    pytest.skip(str(e), allow_module_level=True)


@pytest.fixture
def make():
    opened = []

    def _make(**kw):
        env = AbadiaEnv(**kw)
        opened.append(env)
        return env

    yield _make
    for env in opened:
        env.close()


def play(env, actions):
    """Comparable trajectory: position, room and reward of each step."""
    output = []
    for a in actions:
        obs, r, done, _, info = env.step(a)
        output.append((obs["state"].tobytes(), obs["cells"].tobytes(), r, info["x"], info["y"]))
        if done:
            break
    return output


def test_follows_the_gymnasium_api(make):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(make(), skip_render_check=True)


def test_registered():
    env = gym.make("Abadia-v0")
    env.reset(seed=0)
    env.close()


def test_forward_and_turn(make):
    env = make(max_initial_waits=0)
    _, i0 = env.reset(seed=0)
    *_, i1 = env.step(Action.FORWARD)
    assert (i1["x"], i1["y"]) == (i0["x"] + 1, i0["y"])
    for expected in (1, 2, 3, 0):
        *_, i = env.step(Action.LEFT)
        assert i["orientation"] == expected
    *_, i = env.step(Action.RIGHT)
    assert i["orientation"] == 3


@pytest.mark.parametrize("frames", [2, 4, 8])
def test_one_turn_per_action(make, frames):
    env = make(frames_per_action=frames, max_initial_waits=0)
    env.reset(seed=0)
    *_, i = env.step(Action.LEFT)
    assert i["orientation"] == 1


def test_same_seed_same_game(make):
    env = make()
    actions = np.random.default_rng(0).choice(9, 3000, p=[0.04, 0.6] + [0.36 / 7] * 7)
    env.reset(seed=3)
    first = play(env, actions)
    env.reset(seed=99)  # another game in between: the reset must leave no trace
    play(env, actions[::-1])
    env.reset(seed=3)
    assert play(env, actions) == first


def test_losing_terminates_and_can_be_reset(make):
    env = make(max_initial_waits=0)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(20_000):
        _, r, terminated, _, info = env.step(rng.choice([1, 1, 1, 2, 3]))
        if terminated:
            break
    assert terminated and info["failed"] and not info["completed"]
    assert r < 0
    _, info = env.reset()
    assert info["obsequium"] == 31 and not info["failed"]


def test_save_and_load(make):
    env = make(max_initial_waits=0)
    env.reset(seed=0)
    for _ in range(5):
        env.step(Action.FORWARD)
    *_, before = env.step(Action.LEFT)
    game = env.save()
    for _ in range(50):
        env.step(Action.FORWARD)
    _, after = env.reset(options={"game": game})
    for k in ("x", "y", "orientation", "obsequium", "day", "hour", "objects", "screen"):
        assert after[k] == before[k], k


# Position of each block of the `state` vector.
CAMERA, PHRASES, NUMERAL, CHARACTERS, OBJECTS = 35, slice(36, 93), slice(93, 96), slice(96, 145), slice(145, 169)
FIRST_OBJECT = 8 + 7  # in the saved game, 8 characters and 7 doors come first
PARCHMENT = 3


def place(game, entity, x, y, height):
    """Move a character or object in a saved game, where the engine names the fields in Spanish."""
    lines = game.split("\n")
    for field, value in (("posX", x), ("posY", y), ("altura", height)):
        where = [n for n, line in enumerate(lines) if line.endswith(f"// {field}")]
        lines[where[entity]] = f"{value}// {field}"
    return "\n".join(lines)


@pytest.mark.parametrize("window, side", [(15, 15), (7, 7), (None, 24)])
def test_window_size(make, window, side):
    env = make(observer=VisibleObserver(window))
    obs, _ = env.reset(seed=0)
    assert obs["cells"].shape == (2, side, side) and obs["state"].shape == (169,)
    assert env.observation_space.contains(obs)


@pytest.mark.parametrize("window", [0, 14, -3])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="odd"):
        VisibleObserver(window)


def test_window_tells_whether_the_way_is_clear(make):
    """The two rotated cells in front must match what the engine does."""
    env = make()
    obs, info = env.reset(seed=0)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(20_000):
        action = rng.choice([Action.FORWARD, Action.LEFT, Action.RIGHT], p=[0.7, 0.15, 0.15])
        (a, b), occupied = obs["cells"][:, 6, 6:8]
        before, orientation = (info["x"], info["y"]), info["orientation"]
        checkable = action == Action.FORWARD and not info["on_stairs"] and not occupied.any()
        obs, _, done, _, info = env.step(action)
        if checkable and info["camera"] == 0:
            free = a == b != 2
            advance = (info["x"], info["y"]) != before
            # Not the other way round: a character may step in front during the action.
            assert free or not advance
            seen.add((bool(free), advance, orientation))
        if done:
            obs, info = env.reset()
    assert seen >= {(v, v, o) for v in (True, False) for o in range(4)}


def test_turning_keeps_the_surroundings(make):
    env = make(max_initial_waits=0)
    obs, _ = env.reset(seed=0)
    ground = obs["cells"][0]
    rotated = env.step(Action.LEFT)[0]["cells"][0]
    # The body takes up 4 cells, so the center shifts by one when turning.
    assert np.array_equal(np.rot90(ground, -1)[:-1], rotated[1:])


def test_last_phrase(make):
    env = make(max_initial_waits=0)
    obs, _ = env.reset(seed=0)
    assert obs["state"][PHRASES].argmax() == 56  # none
    rng, last = np.random.default_rng(0), 56
    for _ in range(3_000):
        obs, _, done, _, info = env.step(rng.choice([1, 1, 1, 2, 3]))
        last = info["phrases"][-1] if info["phrases"] else last
        assert obs["state"][PHRASES].sum() == 1 and obs["state"][PHRASES].argmax() == last
        if done:
            break
    assert last != 56
    assert env.reset()[0]["state"][PHRASES].argmax() == 56


def test_objects_and_parchment_numeral(make):
    env = make(max_initial_waits=0)
    _, i = env.reset(seed=0)
    # Guillermo faces +x and wears the glasses: the parchment, three cells ahead.
    game = place(env.save(), FIRST_OBJECT + PARCHMENT, i["x"] + 3, i["y"], i["height"])
    numbers = set()
    for seed in range(12):
        obs, _ = env.reset(seed=seed, options={"game": game})
        seen = obs["state"][OBJECTS].reshape(8, 3)[PARCHMENT]
        assert seen == pytest.approx([1, 0, -3 / 40])  # in front is "up"
        assert not obs["state"][NUMERAL].any()
        for _ in range(5):
            obs, *_, info = env.step(Action.FORWARD)
        assert 0 in info["phrases"] or obs["state"][PHRASES].argmax() == 0
        assert not obs["state"][OBJECTS].reshape(8, 3)[PARCHMENT].any()
        assert obs["state"][NUMERAL].sum() == 1
        numbers.add((seed, int(obs["state"][NUMERAL].argmax())))
    assert len({n for _, n in numbers}) > 1
    # The same seed gives the same numeral.
    env.reset(seed=0, options={"game": game})
    for _ in range(5):
        obs, *_ = env.step(Action.FORWARD)
    assert (0, int(obs["state"][NUMERAL].argmax())) in numbers


def test_nothing_is_visible_in_the_dark(make):
    env = make(max_initial_waits=0)
    env.reset(seed=0)
    game = place(env.save(), 0, 0x68, 0x58, 0x18)  # library, without the lamp
    game = place(game, 1, 0x6B, 0x58, 0x18)
    obs, info = env.reset(options={"game": game})
    assert info["floor"] == 2 and info["in_dark"]
    assert (obs["cells"][0] == 2).all() and not obs["cells"][1].any()
    assert not obs["state"][CHARACTERS].any() and not obs["state"][OBJECTS].any()


def test_image(make):
    env = make(render_mode="rgb_array", observer=ImageObserver())
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    image = env.render()
    assert image.shape == (200, 320, 3) and image.std() > 10


def test_custom_action_space(make):
    env = make(actions=(Action.FORWARD, Action.LEFT), max_initial_waits=0)
    assert env.action_space.n == 2
    env.reset(seed=0)
    *_, i = env.step(1)
    assert i["orientation"] == 1


def test_one_game_per_process(make):
    make()
    with pytest.raises(RuntimeError, match="There is already an open game"):
        AbadiaEnv()


def test_expulsion_advance_is_not_rewarded(make):
    """At vespers he must go to mass: otherwise the abbot expels him and the game moves to compline."""
    env = make(max_initial_waits=0)
    env.reset(seed=0)
    game = re.sub(r"(?m)^4// momentoDia$", "5// momentoDia", env.save())
    _, info = env.reset(options={"game": game})
    assert info["hour"] == 5
    total, terminated = 0.0, False
    for _ in range(5_000):
        _, r, terminated, _, info = env.step(Action.NOOP)
        total += r
        if terminated:
            break
    assert terminated and info["expelled"] and info["hour"] == 6
    assert info["progress"] == 5
    assert total < 0


def test_progress():
    e = {"day": 2, "hour": 3, "bonus": 0b101, "completed": False}
    assert progress(e) == 7 + 3 + 8


def test_clock_counts_steps_within_the_hour(make):
    env = make(observer=VisibleObserver(15, clock=True))
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs) and obs["state"][-1] == 0
    for n in range(1, 4):
        assert env.step(0)[0]["state"][-1] == pytest.approx(n / 1000)
    saved = env.save()
    obs, _ = env.reset(seed=0, options={"game": saved, "hour_steps": 3})
    assert obs["state"][-1] == pytest.approx(0.003)
    assert env.step(0)[0]["state"][-1] == pytest.approx(0.004)
    before = None
    env.reset(seed=0)
    for _ in range(3000):
        obs, _, done, _, info = env.step(0)
        now = info["day"], info["hour"]
        if before not in (None, now):
            assert obs["state"][-1] == 0
            break
        before = now
        if done:
            pytest.fail("the game ends without the hour changing")
