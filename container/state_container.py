from enum import IntEnum


class State(IntEnum):
    IDLE = 0
    PLAYING = 1
    FAILED = 1 << 1
    PASSED = 1 << 2
    RESETTING = 1 << 3


class EpisodeEndReason(IntEnum):
    NONE = 0
    FAILED = 1
    PASSED = 2


class PlayingState(IntEnum):
    NOTPLAYING = 0
    BREAK = 1
    PLAYING = 2
