"""The guide: plays the whole game walking over the map. It knows where everything is and what to do at each hour of the day.

It is not a network and does not learn: it is the one that teaches the student. It answers no to going to sleep and picks up
the lamp and the parchment without counting steps, so that a network that cannot see how long the hour has lasted can imitate it.

    uv run imitation/guide.py 20     # how many games out of 20 it wins on its own
"""

import collections
import multiprocessing as mp
import sys

import abbey_map
import game
import numpy as np
from abbey_map import AHEAD

NIGHT, PRIME, TERCE, SEXT, NONES, VESPERS, COMPLINE = range(7)
NOOP, FORWARD, LEFT, RIGHT, MOVE_ADSO, DROP, QR, YES, NO = range(9)
KEY2, KEY1, PARCHMENT, GLASSES, GLOVES, BOOK = 4, 8, 16, 32, 64, 128  # what Guillermo carries
LAMP, KEY3 = 1, 2  # what Adso carries
ADSO, ABBOT, JORGE = 1, 3, 6  # in the engine's list of characters
MIRROR_OPEN = 0x400
MIRROR = {1: 0x6D, 2: 0x69, 3: 0x65}  # in front of which step QR is pressed, by the Roman numeral on the parchment


def at(*spot):
    """Being exactly at (x, y, height, orientation)."""
    return lambda q: (q[0], q[1], q[2], q[5]) == spot


CHURCH, REFECTORY, CELL = at(132, 75, 2, 1), at(56, 57, 2, 1), at(167, 26, 2, 1)


def abbot_cell(q):  # if he goes in with him, he is expelled
    return 80 <= q[0] < 96 and 48 <= q[1] < 64 and q[2] < 13


def night_door(q):  # closed at night
    return 157 <= q[0] <= 160 and 38 <= q[1] <= 46 and q[2] < 5


def by_abbot_cell(q):  # where he waits for him to come out, without blocking his way
    return abs(q[0] - 101) + abs(q[1] - 61) <= 1 and q[2] == 2


def _route(name):
    """A route already walked in another game: [(pose, move, whether he already had what he is going for)]."""
    return [((x, y, h, bool(d), bool(g), o), a, have_it) for (x, y, h, d, g, o), a, have_it in abbey_map.ROUTES[name]]


ROUTE = {n: _route(n) for n in ("key3", "parchment", "key1")}


def _cell_lap():
    """A lap around the cell that never repeats a pose: {(x, y, orientation): move}."""
    x, y, o = 167, 26, 1
    lap = {}
    for a in [1] * 4 + [3] + [1] * 4 + [3] + [1] * 4 + [3] + [1] * 2 + [2] + [1] * 6:
        lap[x, y, o] = a
        if a == FORWARD:
            x, y = x + AHEAD[o][0], y + AHEAD[o][1]
        else:
            o = (o + (1 if a == LEFT else -1)) % 4
    return lap


CELL_LAP = _cell_lap()
GROUND = None  # the map, one for all the games of the process


class GameOver(Exception):
    """The game has ended, and how."""


class Guide:
    def __init__(self, i: dict, seed: int) -> None:
        global GROUND
        if GROUND is None:
            GROUND = abbey_map.read_map()
        self.ground = GROUND
        self.i = i
        self.rng = np.random.default_rng(seed)
        self.moves = []
        self.bumps = collections.Counter()  # cells that could not be entered with nobody near
        self.tries = collections.Counter()
        self.engine = game.E.unwrapped
        self.had_book = self.library_seen = False

    # --- what it sees ---

    def day_hour(self) -> tuple[int, int]:
        if self.i["objects"] & BOOK:
            self.had_book = True  # Jorge takes it away later: it must be remembered
        return self.i["day"], self.i["hour"]

    def character(self, n: int) -> tuple[int, int, int, int]:
        """x, y, height and orientation."""
        return tuple(int(v) for v in self.engine._characters[n][1:5])

    def where(self) -> tuple[int, int, int]:
        return self.i["x"], self.i["y"], self.i["orientation"]

    def has(self, objects: int, adso: int = 0) -> bool:
        adso_objects = int(self.engine._characters[ADSO][5])
        return (int(self.i["objects"]) & objects) == objects and (adso_objects & adso) == adso

    def nobody_near(self) -> bool:
        return all(abs(int(p[1]) - self.i["x"]) + abs(int(p[2]) - self.i["y"]) > 5 for p in self.engine._characters[2:])

    def own_ground(self) -> None:  # the map is shared by all the games: changes go in a copy
        if self.ground is GROUND:
            self.ground = abbey_map.AbbeyMap(self.ground)

    def learn_ground(self) -> None:
        self.own_ground()
        game.learn_ground(self.ground)

    # --- moving ---

    def act(self, a: int, is_example: bool = True) -> None:
        """Make one move. `is_example=False`: blind attempts, which are no example of anything."""
        *_, te, co, self.i = game.E.step(int(a))
        self.record(a, te or co)

    def record(self, a: int, over: bool) -> None:
        self.moves.append(int(a))
        self.day_hour()
        if over:
            raise GameOver("WON" if self.engine._state["completed"] else "died")
        if self.i["expelled"]:
            raise GameOver("expelled")

    def wait(self, m, n=float("inf"), a=NOOP) -> None:
        while self.day_hour() == m and n > 0:
            self.act(a)
            n -= 1

    def walk_to(self, goal, m, avoid=lambda q: False, max_moves=float("inf"), limit=float("inf")) -> bool:
        """Walk to `goal` while the hour `m` lasts, without stepping on `avoid` and with at most `max_moves` moves. True if it arrives."""
        plan = []
        failures = 0
        n0 = len(self.moves)

        def avoids(q):
            return avoid(q) or self.bumps.get((m, q[:3]), 0) >= 4

        while self.day_hour() == m and len(self.moves) - n0 < max_moves:
            q = game.pose(self.i)
            if goal(q):
                return True
            if not plan:
                ground = self.ground
                if failures:  # go around whoever is in the way
                    ground = dict(ground)
                    for p in self.engine._characters[1 if failures % 3 else 2 :]:
                        if abs(int(p[1]) - q[0]) + abs(int(p[2]) - q[1]) < 12:
                            self._occupy(ground, p)
                plan = abbey_map.route(ground, q, goal, avoids, limit)
                if plan is None and failures:
                    plan = abbey_map.route(self.ground, q, goal, avoids, limit)
                if plan is None:
                    self.act(int(self.rng.choice([0, 1, 2, 3])), False)
                    failures += 1
                if not plan:
                    plan = []
                    if failures > 40:
                        return False
                    continue
            a = plan.pop(0)
            expected = abbey_map.advance(self.ground, q) if a == FORWARD else abbey_map.turn(q, 1 if a == LEFT else -1)
            self.act(a)
            if self.day_hour() != m or game.pose(self.i) == expected:
                continue
            failures += 1
            plan = []
            if a == FORWARD and expected and self.nobody_near():
                self.bumps[m, expected[:3]] += 1
            if failures % 6 == 5:
                self.make_room(m, avoid=avoid)
                continue
            ax, ay, *_ = self.character(ADSO)
            dx, dy = AHEAD[self.i["orientation"]]
            fx, fy = ax - self.i["x"], ay - self.i["y"]
            # if it is Adso who is in front, make him move
            if a == FORWARD and failures % 6 < 4 and 0 < fx * dx + fy * dy < 6 and abs(fx * dy) + abs(fy * dx) < 2:
                for _ in range(3):
                    if self.day_hour() != m:
                        return False
                    self.act(MOVE_ADSO)
                continue
            for _ in range(int(self.rng.integers(1, 2 + min(failures, 6)))):
                if self.day_hour() != m:
                    return False
                a = int(self.rng.choice([0, 1, 4, 2, 3], p=[0.3, 0.1, 0.3, 0.15, 0.15]))
                w = abbey_map.advance(self.ground, game.pose(self.i))
                self.act(NOOP if a == FORWARD and w and avoid(w) else a, False)
        return False

    @staticmethod
    def _occupy(ground: dict, p, excluding=None) -> None:
        for dx in (0, 1):
            for dy in (0, 1):
                if (int(p[1]) - dx, int(p[2]) - dy) != excluding:
                    ground[abbey_map.floor(int(p[3])), int(p[1]) - dx, int(p[2]) - dy] = 60

    def make_room(self, m, n=14, avoid=lambda q: False) -> None:
        """Stuck with someone: step a few cells aside in any free direction, so that they rearrange themselves."""
        ground = dict(self.ground)
        q = game.pose(self.i)
        x, y = q[:2]
        for p in self.engine._characters[1:]:
            self._occupy(ground, p, excluding=(x, y))
        for distance in (int(self.rng.integers(5, 10)), 4, 3):
            for o in self.rng.permutation(4):
                ux, uy = AHEAD[int(o)]
                plan = abbey_map.route(ground, q, lambda w: (w[0] - x) * ux + (w[1] - y) * uy >= distance, avoid)  # noqa: B023
                if plan and len(plan) < 30:
                    for a in plan[:n]:
                        if self.day_hour() != m:
                            return
                        self.act(a, False)
                    return
        self.act(MOVE_ADSO, False)

    def follow(self, m, route, objects=0, adso=0, avoid=lambda q: False) -> None:
        """Follow a route already walked. If it strays, go back over the map to the nearest point of it."""
        j = None
        failures = 0
        while self.day_hour() == m:
            q = game.pose(self.i)
            have_it = self.has(objects, adso)
            if have_it and (j is not None and j >= len(route) or not route[-1][2]):
                return
            if j is None or j >= len(route) or route[j][0] != q or route[j][2] != have_it:
                on_it = [n for n, (w, _, y) in enumerate(route) if w == q and y == have_it and (j is None or n >= j - 12)]
                if not on_it:
                    if failures % 4 == 3:
                        self.make_room(m, avoid=avoid)
                    failures += 1
                    spots = {w for w, _, y in route if y == have_it}
                    if not self.walk_to(lambda w: w in spots, m, avoid, max_moves=40) and failures > 40:  # noqa: B023
                        return
                    j = None
                    continue
                j = on_it[-1] if j is None else on_it[0]
            if m == (2, NONES) and not have_it:
                new = self._retry_key3(m, route, q, avoid)
                if new is not False:
                    j = new
                    continue
            if m == (3, NIGHT) and not have_it:
                # The abbot comes out when the parchment is taken: if it is too soon, he arrives before dawn.
                # Instead of counting steps, 14 cells with a coin toss.
                if q[1] == 91 and q[5] == 2 and 60 <= q[0] <= 73 and self.rng.random() < 0.5:
                    self.act(NO)
                    continue
                if q[1] in (40, 42) and q[5] == 2 and q[0] <= 129:
                    ax, ay, *_ = self.character(ADSO)
                    # Adso opens that door: let him go first, looking at where he is and not counting orders
                    if q[:2] == (129, 42):
                        if not (ay == 40 and ax <= 128) and self.tries["door"] < 120:
                            self.tries["door"] += 1
                            self.act(MOVE_ADSO)
                            continue
                        while j < len(route) and route[j][1] == MOVE_ADSO and route[j][0] == q:
                            j += 1
                    elif q[1] == 40 and q[0] >= 127 and ax >= q[0] and self.tries["door"] < 120:
                        self.tries["door"] += 1
                        self.walk_to(lambda w: (w[0], w[1], w[5]) == (129, 42, 2), m, avoid, max_moves=12)
                        j = None
                        continue
            a = route[j][1]
            self.act(a)
            j += 1
            if j < len(route) and a == FORWARD and game.pose(self.i) == q and route[j][0] != q:  # something is in the way
                j -= 1
                failures += 1
                if failures % 3:
                    self.act(MOVE_ADSO)
                else:
                    self.make_room(m, avoid=avoid)

    def _retry_key3(self, m, route, q, avoid):
        """If Adso has not gone for the key, try again from the landing. -> where to continue, or False if not needed."""
        ax, ay, *_ = self.character(ADSO)
        if q[:2] != (49, 60) or q[5] != 3 or abs(ax - 53) + abs(ay - 55) <= 2 or self.tries["key3"] >= 4:
            return False
        self.tries["key3"] += 1
        self.walk_to(lambda w: (w[0], w[1], w[5]) == (48, 49, 3), m, avoid, max_moves=60)
        q = game.pose(self.i)
        return next((n for n, (w, a, _) in enumerate(route) if w == q and a == MOVE_ADSO), None)

    # --- each thing to be done ---

    def leave_cell(self, m) -> None:
        """The nights when he must go out. Outside the cell the question about sleeping never comes and the night ends: first
        it must be answered with a no. A lap around the cell works as a clock, and the NO is a coin toss on the
        cells before the door."""
        failures = 0
        while self.day_hour() == m and self.i["height"] == 2 and 160 < self.i["x"] < 173 and 20 < self.i["y"] < 32:
            q = self.where()
            if q not in CELL_LAP:
                self.walk_to(lambda w: (w[0], w[1], w[5]) in CELL_LAP, m, max_moves=1)
                continue
            if (q[0] == 169 and q[2] == 3 or q == (169, 26, 2)) and self.rng.random() < (0.6 if q[1] > 28 else 0.5):
                self.act(NO)
                continue
            self.act(CELL_LAP[q])
            if self.day_hour() == m and self.where() == q:
                failures += 1
                self.act(MOVE_ADSO if failures % 3 else int(self.rng.choice([LEFT, RIGHT])), False)

    def follow_abbot(self, m, n=float("inf")) -> None:
        """Right next to the abbot."""
        while self.day_hour() == m and n > 0:
            x, y, h, o = self.character(ABBOT)
            k = len(self.moves)
            if m == (3, TERCE) and self.i["objects"] & PARCHMENT:
                # let him take the parchment: he does so if Guillermo is exactly two cells in front of him
                spot = x + 2 * AHEAD[o][0], y + 2 * AHEAD[o][1]

                def in_front(q):
                    return q[:2] == spot and abs(q[2] - h) < 4  # noqa: B023

                if (self.i["x"], self.i["y"]) == spot:
                    self.act(NOOP)
                elif not self.walk_to(in_front, m, max_moves=3) and len(self.moves) == k:
                    self.act(NOOP)
                n -= max(1, len(self.moves) - k)
                continue

            def near(q):
                return abs(q[0] - x) + abs(q[1] - y) <= 3 and abs(q[2] - h) < 4  # noqa: B023

            if near((self.i["x"], self.i["y"], self.i["height"])):
                self.act(NOOP)
                n -= 1
            else:
                self.walk_to(near, m, abbot_cell, max_moves=3, limit=2500)
                n -= max(1, len(self.moves) - k)
                if len(self.moves) == k and self.day_hour() == m:
                    self.act(NOOP)

    def follow_to_severino(self, m) -> None:
        """Nones of day 5: the abbot goes to Severino's cell. Follow on his heels, going to where he was two cells ago."""
        trail = []
        still = 0
        before = None
        while self.day_hour() == m:
            x, y, h, o = here = self.character(ABBOT)
            c = here[:3]
            if c in trail:
                del trail[trail.index(c) + 1 :]
            else:
                trail.append(c)
            self.learn_ground()  # the doors he opens
            w = trail[max(0, len(trail) - 3)]
            dx, dy = AHEAD[o]
            ground = dict(self.ground)
            self._occupy(ground, (0, x, y, h))

            def spot(q):  # works whichever way he faces, and does not block his way
                ex, ey = q[0] - x, q[1] - y  # noqa: B023
                ahead, side = ex * dx + ey * dy, abs(ex * dy) + abs(ey * dx)  # noqa: B023
                near = -6 <= ex < 6 and -6 <= ey < 6 and abbey_map.floor(q[2]) == abbey_map.floor(h)  # noqa: B023
                return near and not (0 < ahead < 7 and side < 2) and abs(ex) + abs(ey) > 1

            def step_aside(goal):
                plan = abbey_map.route(ground, game.pose(self.i), goal, abbot_cell, 4000)  # noqa: B023
                return plan[0] if plan else NOOP

            a = NOOP
            ex, ey = self.i["x"] - x, self.i["y"] - y
            ahead = ex * dx + ey * dy
            still = still + 1 if c == before else 0
            before = c
            if ahead > 0 and abs(ey * dx) + abs(ex * dy) <= abs(ahead):  # he is coming head-on: wait still
                if still >= 6:  # if he gets stuck, let him pass
                    a = step_aside(lambda q: spot(q) or (q[0] - x) * dx + (q[1] - y) * dy >= 6)  # noqa: B023
            elif still >= 12 and x < 100:
                still = 0
                self.make_room(m, 8, abbot_cell)
                continue
            elif still >= 4 and x < 100 and abs(ex) + abs(ey) < 4:  # they are in each other's way: step aside a little, always the same way
                a = step_aside(lambda q: spot(q) and abs(q[0] - x) + abs(q[1] - y) >= 5)  # noqa: B023
            elif len(trail) > 2 and (self.i["x"], self.i["y"]) != w[:2]:
                for tol in (0, 1, 2):
                    plan = abbey_map.route(
                        ground,
                        game.pose(self.i),
                        lambda q: abs(q[0] - w[0]) + abs(q[1] - w[1]) <= tol and abs(q[2] - w[2]) <= 1,  # noqa: B023
                        abbot_cell,
                        4000,
                    )
                    if plan is not None:
                        break
                a = plan[0] if plan else NOOP
            self.act(a)

    def recover_parchment(self, m) -> None:
        """Take the parchment from the abbot's cell when he is far away."""
        self.follow_abbot(m, max(0, 130 - self.i["hour_steps"]))
        self.walk_to(by_abbot_cell, m, abbot_cell)

        def abbot_far():
            x, y, *_ = self.character(ABBOT)
            return abs(x - 95) + abs(y - 54) >= 45

        still = 0
        before = None
        while self.day_hour() == m and self.i["hour_steps"] < 480:
            c = self.character(ABBOT)[:2]
            still = still + 1 if c == before else 0
            before = c
            if still >= 25 and 96 <= c[0] < 125:  # he cannot get out: clear the corridor and come back once he passes
                still = 0
                self.walk_to(lambda q: q[0] >= 130, m, abbot_cell, max_moves=60)
                for _ in range(60):
                    if self.day_hour() != m or abbot_far():
                        break
                    self.act(NOOP)
                self.walk_to(by_abbot_cell, m, abbot_cell, max_moves=90)
                continue
            if abbot_far():
                self.walk_to(lambda q: self._two_ahead(q) == (84, 60) and q[2] == 2, m)
                for _ in range(4):
                    if self.i["objects"] & PARCHMENT or self.day_hour() != m:
                        break
                    self.act(NOOP)
                self.walk_to(lambda q: q[0] >= 99, m)
                return
            self.act(NOOP)

    @staticmethod
    def _two_ahead(q) -> tuple[int, int]:
        return q[0] + 2 * AHEAD[q[5]][0], q[1] + 2 * AHEAD[q[5]][1]

    def pick_up(self, m, spot, obj) -> None:
        """Go to the pose from which something is picked up and insist until he has it."""
        n = 0
        while not self.has(obj) and self.day_hour() == m and n < 12:
            self.walk_to(at(*spot), m, max_moves=400)
            for _ in range(4):
                if self.has(obj) or self.day_hour() != m:
                    return
                self.act(NOOP)
            n += 1
            if n % 3 == 0:
                self.make_room(m)

    def lamp(self, m) -> None:
        """Have Adso pick up the kitchen lamp: go in ahead of him, turn three times while he comes level
        with the table and send him towards it. The poses work as a clock."""
        n = 0
        while not self.has(0, LAMP) and self.day_hour() == m and n < 12:
            self.walk_to(at(87, 39, 0, 3), m, max_moves=400)
            while self.day_hour() == m and not self.has(0, LAMP):
                q = self.where()
                if q[0] == 87 and q[2] == 3 and 39 <= q[1] < 44:
                    self.act(FORWARD)
                elif q[:2] == (87, 44) and q[2] != 0:
                    self.act(RIGHT)
                else:
                    break
                if self.where() == q:
                    break
            for _ in range(3):
                if self.where() != (87, 44, 0) or self.has(0, LAMP) or self.day_hour() != m:
                    break
                self.act(MOVE_ADSO)
            n += 1
            if n % 4 == 0:
                self.make_room(m)
            if not self.has(0, LAMP):
                self.walk_to(lambda q: q[:3] == (87, 35, 0), m, max_moves=60)

    def last_night(self, m) -> None:
        """Glasses, mirror, Jorge and the exit. It checks what is already done, so it can be resumed halfway."""

        def is_open():
            return bool(int(self.i["bonus"]) & MIRROR_OPEN)

        if not self.i["objects"] & GLASSES and not is_open():
            self.walk_to(lambda q: q[2] >= 24, m, night_door)
            self.walk_to(lambda q: self._two_ahead(q) == (27, 35) and q[2] == 24, m)
            for _ in range(8):
                if self.i["objects"] & GLASSES:
                    break
                self.act(NOOP)
        if not is_open():
            if not int(self.engine._state["roman_numeral"]):
                self.act(NOOP)
                self.act(NOOP)
            number = int(self.engine._state["roman_numeral"])
            if not number:
                raise GameOver("no numeral")
            self.walk_to(lambda q: q[2] >= 24 and q[1] >= 97 and 30 <= q[0] < 48, m)
            self.learn_ground()
            self.walk_to(lambda q: q[:3] == (34, MIRROR[number], 26), m)
            for _ in range(4):
                if is_open():
                    break
                self.act(QR)
        if not self.had_book:
            self._book(m)
        while self.character(JORGE)[0] == 18 and self.i["x"] < 32 and self.i["y"] >= 90:
            self.act(NOOP)
        self.learn_ground()
        self.walk_to(lambda q: 24 <= q[2] < 30 and q[0] < 32 and 32 <= q[1] < 48, m)
        self.wait(m, 300)
        raise GameOver("does not end")

    def _book(self, m) -> None:
        """There is no map behind the mirror: it is learned on entering."""
        if not self.library_seen:
            self.own_ground()
            self.library_seen = True
            for p in [p for p in self.ground if p[0] == 22 and p[1] < 34 and p[2] >= 96]:
                self.ground.pop(p)
        if not (self.i["x"] < 30 and self.i["y"] >= 96):
            self.act(NOOP)
            self.learn_ground()
            self.walk_to(lambda q: q[2] >= 24 and q[0] < 30 and q[1] >= 96, m)
            self.act(NOOP)
        self.learn_ground()
        for r in (6, 4, 3, 2, 1):
            self.walk_to(lambda q: q[2] >= 24 and abs(q[0] - 18) + abs(q[1] - 103) <= r, m)  # noqa: B023
            self.learn_ground()
            for a in (NOOP, NOOP, LEFT) * 4:
                if self.had_book:
                    return
                self.act(a)
            if self.had_book:
                return
        raise GameOver("no book")

    # --- what to do at each hour ---

    def play_hour(self) -> None:
        m = day, hour = self.day_hour()
        if hour in (PRIME, VESPERS):
            self.walk_to(CHURCH, m, (lambda q: q[0] < 0x60) if hour == PRIME else lambda q: False)
            self.wait(m, 1)
        elif hour == SEXT:
            self.walk_to(REFECTORY, m, abbot_cell)
            self.wait(m, 1)
            self.tries[m] += 1
            if self.tries[m] % 450 == 0:
                self.make_room(m)
        elif hour == COMPLINE:
            self.walk_to(CELL, m)
            self.wait(m, 1)
        elif hour == TERCE:
            self._terce(m, day)
        elif hour == NONES:
            self._nones(m, day)
        else:
            self._night(m, day)

    def _terce(self, m, day) -> None:
        if day == 3:
            self.follow_abbot(m)
        elif day in (5, 6) and self.i["objects"] & KEY1 and not self.i["objects"] & PARCHMENT:
            self.recover_parchment(m)
            inside = self.i["objects"] & PARCHMENT and abbot_cell((self.i["x"], self.i["y"], 2))
            self.walk_to(REFECTORY, m, (lambda q: False) if inside else abbot_cell)
            self.wait(m)
        else:
            self.follow_abbot(m, 60)
            self.walk_to(REFECTORY, m)
            self.wait(m)

    def _nones(self, m, day) -> None:
        if day == 1:
            self.follow_abbot(m)
            return
        if day == 2:
            self.follow(m, ROUTE["key3"], adso=KEY3)
        elif day == 3:
            self.lamp(m)
        elif day == 5:
            self.follow_to_severino(m)
        elif day == 6:
            self.pick_up(m, (53, 55, 15, 1), KEY2)
            self.pick_up(m, (105, 85, 2, 0), GLOVES)
        self.walk_to(CHURCH, m, abbot_cell)
        self.wait(m)

    def _night(self, m, day) -> None:
        if day == 7:
            self.leave_cell(m)
            self.last_night(m)
            return
        if day == 3:
            self.leave_cell(m)
            self.follow(m, ROUTE["parchment"], PARCHMENT, avoid=night_door)
            self.wait(m, 1)
            return
        x, y, o = self.where()
        away = not CELL((x, y, self.i["height"], 0, 0, o)) and (x < 165 or y > 45)
        if day == 5 and (not self.i["objects"] & KEY1 or away):
            self.leave_cell(m)
            self.follow(m, ROUTE["key1"], KEY1, avoid=night_door)
        self.walk_to(CELL, m, night_door)
        self.wait(m, a=YES)

    def play(self) -> str:
        """Play to the end and say how it ends: WON, died, expelled..."""
        try:
            while len(self.moves) < 30_000:
                self.play_hour()
        except GameOver as ending:
            return str(ending)
        return "limit"


def _game(seed: int) -> tuple:
    _, i = game.E.reset(seed=seed)
    guide = Guide(i, seed)
    return guide.play(), guide.day_hour(), guide.moves


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    with mp.Pool(game.PROCESSES, game.open_game) as p:
        finals = p.map(_game, range(1_000_000, 1_000_000 + games), chunksize=1)
    print("wins", sum(f[0] == "WON" for f in finals), "out of", games)
    for (ending, (day, hour)), n in collections.Counter(f[:2] for f in finals if f[0] != "WON").most_common():
        print(f"  {n} {ending} on day {day}, hour {hour}")
