from dataclasses import dataclass
from enum import Enum, auto

from .target_tracker import ObjectType


class RewardType(Enum):
    pass


class HitResult(Enum):
    GREAT = auto()
    GOOD = auto()
    OK = auto()
    MEH = auto()
    MISS = auto()

    LARGE_TICK_HIT = auto()
    LARGE_TICK_MISS = auto()

    SMALL_BONUS = auto()
    LARGE_BONUS = auto()

    SLIDERTAIL_HIT = auto()
    IGNORE_HIT = auto()
    IGNORE_MISS = auto()

@dataclass(slots=True)
class RewardStruct:
    object_id: int
    object_type: ObjectType
    reward_type: RewardType
    hit_result: HitResult


class RewardTracker:
    def __init__(self) -> None:
        pass
