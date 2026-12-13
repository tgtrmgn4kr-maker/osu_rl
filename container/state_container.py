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
    # The player is not currently in gameplay or has failed but still at the gameplay screen.
    NOTPLAYING = 0
    # The local player is in a break or paused.
    BREAK = 1
    # The local player is in active gameplay.
    PLAYING = 2
