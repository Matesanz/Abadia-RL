"""Actions the engine understands and the default set the agent sees."""

from enum import IntEnum


class Action(IntEnum):
    """Actions of the C++ bridge (same order as `enum Action` in cpp/bridge.cpp)."""

    NOOP = 0
    FORWARD = 1
    LEFT = 2
    RIGHT = 3
    ADSO = 4  # moves Adso in the direction Guillermo is facing
    DROP = 5  # drops an object; they are picked up by walking over them
    QR = 6  # Q+R together: opens the mirror
    YES = 7
    NO = 8


# To try another space just pass another tuple to AbadiaEnv(actions=...).
ACTIONS = tuple(Action)
