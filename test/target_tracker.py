from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto

from container.soft_reset_buffer import SoftResetBuffer


class ObjectType(IntEnum):
    """The hitobjects in osu"""

    NONE = 0

    CIRCLE = 1

    SLIDER_HEAD = 2
    SLIDER_TAIL = 3
    SLIDER = 4
    SLIDER_REPEAT = 5
    SLIDER_TICK = 6

    SPINNER = 7
    SPINNER_TICK = 8
    SPINNER_BONUS_TICK = 9


class HitResult(IntEnum):
    NONE = 0

    GREAT = 1
    GOOD = 2
    OK = 3
    MEH = 4
    MISS = 5

    LARGE_TICK_HIT = 6
    LARGE_TICK_MISS = 7

    SMALL_BONUS = 8
    LARGE_BONUS = 9

    SLIDERTAIL_HIT = 10
    IGNORE_HIT = 11
    IGNORE_MISS = 12


int_to_hitResult = {
    0: HitResult.NONE,
    1: HitResult.GREAT,
    2: HitResult.GOOD,
    3: HitResult.OK,
    4: HitResult.MEH,
    5: HitResult.MISS,
    6: HitResult.LARGE_TICK_HIT,
    7: HitResult.LARGE_TICK_MISS,
    8: HitResult.SMALL_BONUS,
    9: HitResult.LARGE_BONUS,
    10: HitResult.SLIDERTAIL_HIT,
    11: HitResult.IGNORE_HIT,
    12: HitResult.IGNORE_MISS,
}
int_to_object_type = {
    0: ObjectType.NONE,
    1: ObjectType.CIRCLE,
    2: ObjectType.SLIDER_HEAD,
    3: ObjectType.SLIDER_TAIL,
    4: ObjectType.SLIDER,
    5: ObjectType.SLIDER_REPEAT,
    6: ObjectType.SLIDER_TICK,
    7: ObjectType.SPINNER,
    8: ObjectType.SPINNER_TICK,
    9: ObjectType.SPINNER_BONUS_TICK,
}


class TargetPhase(Enum):
    # No target is alive so there is nothing to track
    NONE = auto()

    # Tracking the next target for the judgement
    WAITING_JUDGEMENT = auto()

    # Following the sliderball
    FOLLOWING_SLIDER_BALL = auto()

    # Following the circle that exists from last frame
    FOLLOWING_CIRCLE = auto()


@dataclass(slots=True, frozen=True)
class TargetId:
    object_id: int = 0
    object_type: ObjectType = ObjectType.NONE


@dataclass(slots=True, frozen=True)
class TrackTarget:
    targetId: TargetId = field(default_factory=TargetId)
    time_to_hit: float = -1.0
    distance: float = 0.0

@dataclass(slots=True)
class TrackerRewardEvent:
    target_id: int = 0
    object_type: ObjectType = ObjectType.NONE
    hit_result: HitResult = HitResult.NONE

    def reset(self):
        self.target_id = 0
        self.object_type = ObjectType.NONE
        self.hit_result = HitResult.NONE


@dataclass(slots=True)
class TrackSliderBall:
    object_id: int = 0
    distance: float = 0.0
    progress: float = -1.0

    def reset(self):
        self.object_id = 0
        self.distance = 0.0
        self.progress = -1.0


@dataclass(slots=True)
class TrackFrame:
    frame_id: int = 0

    targets: SoftResetBuffer[TrackTarget] = field(default_factory=SoftResetBuffer)
    slider_ball: TrackSliderBall = field(default_factory=TrackSliderBall)

    rewards: SoftResetBuffer[TrackerRewardEvent] = field(
        default_factory=SoftResetBuffer
    )

    target_count: int = 0
    reward_count: int = 0

    def reset(self):
        self.targets.reset()
        self.rewards.reset()
        self.slider_ball.reset()


class TargetTracker:
    def __init__(self, distance_coefficient: float = 0.1):
        self.alive_objects: dict[int, TargetId] = {}
        self.judged_objects: set[TargetId] = set()
        self.last_distance: float | None = None
        self.target_phase = TargetPhase.WAITING_JUDGEMENT
        self.distance_coefficient = distance_coefficient
        self.focusing_target_id = None

    def clear(self):
        self.alive_objects.clear()
        self.judged_objects.clear()
        self.focusing_target_id = None
        self.last_distance = None

    def judge(self, reward: TrackerRewardEvent) -> bool:
        """
        If a hitcircle has been judged, the target should been changed and
        the hitcircle should be removed from the alive objects.
        Otherwise, if a slider has been judged, the target should been changed to its sliderball
        """

        judged_target = self.alive_objects.pop(reward.target_id, None)

        if judged_target is not None:
            self.judged_objects.add(judged_target)

        # The sliderhead is already popped and it is tracking the sliderball
        match reward.object_type:
            case ObjectType.CIRCLE | ObjectType.SLIDER:
                self.target_phase = TargetPhase.WAITING_JUDGEMENT

            case (
                ObjectType.SLIDER_HEAD
                | ObjectType.SLIDER_TICK
                | ObjectType.SLIDER_REPEAT
                | ObjectType.SLIDER_TAIL
            ):
                self.target_phase = TargetPhase.FOLLOWING_SLIDER_BALL

            case (
                ObjectType.SPINNER
                | ObjectType.SPINNER_TICK
                | ObjectType.SPINNER_BONUS_TICK
            ):
                ...  # I will implement it later

        return True

    def update(self, frame: TrackFrame) -> float:
        """
        Return the reward of the distance of the cursor and the target.
        The first judged object of a Slider is the SLIDER_HEAD,
        and towards the end of a SliderBall (About at the progress of 90%),
        there will be a judgement of SLIDER_TAIL.
        When the progress of the sliderball runs to 100% there will be a SLIDER
        """
        reward = 0.0

        match self.target_phase:
            case TargetPhase.FOLLOWING_SLIDER_BALL:
                assert self.last_distance is not None, (
                    "Last distance should not be None here."
                )
                distance_reward = self.last_distance - frame.slider_ball.distance
                reward = distance_reward * self.distance_coefficient
                self.last_distance = frame.slider_ball.distance

            case TargetPhase.FOLLOWING_CIRCLE:
                assert self.last_distance is not None, (
                    "Last distance should not be None here."
                )
                for target in frame.targets:
                    if self.focusing_target_id == target.targetId:
                        distance_reward = self.last_distance - target.distance
                        reward = distance_reward * self.distance_coefficient

            case TargetPhase.WAITING_JUDGEMENT:
                for target in frame.targets:
                    if target not in self.judged_objects:
                        self.focusing_target_id = target.targetId
                        self.last_distance = target.distance

                        match target.targetId.object_type:
                            case ObjectType.CIRCLE:
                                self.target_phase = TargetPhase.FOLLOWING_CIRCLE

                            case ObjectType.SLIDER:
                                self.target_phase = TargetPhase.FOLLOWING_SLIDER_BALL

                            case ObjectType.SPINNER:
                                ...

                        break

        return reward
