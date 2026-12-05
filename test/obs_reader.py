import ctypes
import mmap
import time
from ctypes import Array

import torch

from config import DEVICE
from container.state_container import PlayingState

from .player_struct import (
    OsuObjectData,
    RewardEvent,
    SharedObservation,
    reward_dict,
    struct_size,
)
from .target_tracker import (
    HitResult,
    ObjectType,
    TargetId,
    TargetTracker,
    TrackerRewardEvent,
    TrackFrame,
    TrackSliderBall,
    TrackTarget,
    int_to_hitResult,
    int_to_object_type,
)


class OsuReader:
    def __init__(self) -> None:
        try:
            self.shmem = mmap.mmap(
                -1, struct_size, tagname="osu_obs", access=mmap.ACCESS_WRITE
            )
        except FileNotFoundError:
            time.sleep(0.001)
            print("NotFound")
            raise
        self.data_start_offset = ctypes.sizeof(SharedObservation)
        self.reward_start_offset = (
            ctypes.sizeof(SharedObservation) + ctypes.sizeof(OsuObjectData) * 10
        )
        self.data_array = OsuObjectData * 10
        self.reward_array = RewardEvent * 10

        self.obs = SharedObservation.from_buffer(self.shmem)
        self.data = self.data_array.from_buffer(self.shmem, self.data_start_offset)
        self.rewards = self.reward_array.from_buffer(
            self.shmem, self.reward_start_offset
        )

        self.target_tracker = TargetTracker()

        self.last_frame_id: int | None = None
        self.last_frame_distance = 0

        # Env condition
        self.playing = 0

        self.tracker_slider_ball = TrackSliderBall()
        self.tracker_reward = TrackerRewardEvent()
        self.tracker_frame = TrackFrame()

    def reset(self):
        self.last_frame_distance = 0

    @property
    def is_playing(self) -> bool:
        assert self.obs is not None
        return self.obs.PlayingState == PlayingState.PLAYING

    @property
    def is_truncated(self) -> bool:
        assert self.obs is not None and self.rewards is not None
        return any(event.Failed for event in self.rewards)

    def get_done(self) -> torch.Tensor:
        done = self.is_truncated or not self.is_playing

        return torch.tensor(
            done,
            dtype=torch.bool,
            device=DEVICE,
        )

    @property
    def slider_ball_exists(self):
        assert self.obs is not None
        return (self.obs.SliderRuntimeData.Progress == -1) or (
            self.obs.SliderRuntimeData.Progress == 1
        )

    def collect_reward(self) -> float:
        if self.obs is None or self.rewards is None or not self.obs.PlayingState:
            return False

        judge_reward = 0.0

        for reward in self.rewards:
            if reward.EventID == 0:
                break

            judge_reward += reward_dict.get(reward.ResultType, 0.0)

            object_type = int_to_object_type.get(reward.ObjectType, ObjectType.NONE)
            hit_result = int_to_hitResult.get(reward.ResultType, HitResult.NONE)

            self.target_tracker.judge(
                TrackerRewardEvent(reward.ObjectID, object_type, hit_result)
            )

        return judge_reward

    def read(self) -> tuple[torch.Tensor, torch.Tensor]:

        self.tracker_frame.reset()

        obs = self.get_obs()

        judged_reward = self.collect_reward()

        reward = self.target_tracker.update(self.tracker_frame) + judged_reward

        return obs, torch.tensor(reward, dtype=torch.float32, device=DEVICE)

    def get_obs(self) -> torch.Tensor:
        """
        Make sure that the observation is not None and the frame ID is not
        the same as the last frame ID. If the frame ID is the same,
        then wait for the next frame. Then return the observation.
        """

        self.playing = self.obs.PlayingState

        # Waiting for read data of the next frame
        while (
            self.playing
            and self.last_frame_id is not None
            and self.obs.FrameID == self.last_frame_id
        ):
            time.sleep(0.001)
            self.playing = int(self.obs.PlayingState)

        result = self.flatten_obs(self.obs, self.data)
        self.last_frame_id = int(self.obs.FrameID)

        return result

    def flatten_obs(
        self, obs: SharedObservation, objects: Array[OsuObjectData]
    ) -> torch.Tensor:
        result = [
            obs.CursorRuntimeData.X,
            obs.CursorRuntimeData.Y,
            obs.CursorRuntimeData.VelocityX,
            obs.CursorRuntimeData.VelocityY,
            obs.SliderRuntimeData.X,
            obs.SliderRuntimeData.Y,
            obs.SliderRuntimeData.DistanceToCursorX,
            obs.SliderRuntimeData.DistanceToCursorY,
            obs.SliderRuntimeData.ScalarDistance,
            obs.SliderRuntimeData.Velocity,
            obs.SliderRuntimeData.Progress,
            obs.SliderRuntimeData.DirectionX,
            obs.SliderRuntimeData.DirectionY,
            obs.SpinnerRuntimeData.SpinsPerMinute,
            obs.SpinnerRuntimeData.RequiredSPM,
            obs.SpinnerRuntimeData.Progress,
            obs.SpinnerRuntimeData.RemainingTime,
        ]

        if obs.SliderRuntimeData.Progress != -1:
            self.tracker_frame.slider_ball.object_id = obs.SliderRuntimeData.ObjectID
            self.tracker_frame.slider_ball.distance = (
                obs.SliderRuntimeData.ScalarDistance
            )
            self.tracker_frame.slider_ball.progress = obs.SliderRuntimeData.Progress

        for obj in objects:
            result.extend(
                [
                    float(obj.IsCircle),
                    float(obj.IsSlider),
                    float(obj.IsSpinner),
                    obj.X,
                    obj.Y,
                    obj.DistanceToCursorX,
                    obj.DistanceToCursorY,
                    obj.ScalarDistance,
                    obj.TimeToHit,
                ]
            )

            # TargetTracker collecting targets
            if obj.IsCircle:
                tracker_target = TrackTarget(
                    TargetId(obj.ObjectID, ObjectType.CIRCLE),
                    obj.TimeToHit,
                    obj.ScalarDistance,
                )

            elif obj.IsSlider:
                tracker_target = TrackTarget(
                    TargetId(obj.ObjectID, ObjectType.SLIDER),
                    obj.TimeToHit,
                    obj.ScalarDistance,
                )

            elif obj.IsSpinner:
                tracker_target = TrackTarget(
                    TargetId(obj.ObjectID, ObjectType.SPINNER),
                    obj.TimeToHit,
                )

            else:  # If it is empty, there is no need to collect for target tracker
                continue

            self.tracker_frame.targets.collect(tracker_target)

        result_tensor = torch.tensor(result, dtype=torch.float32)
        torch.nan_to_num(
            result_tensor, posinf=0.0, neginf=0.0, nan=0.0, out=result_tensor
        ).to(DEVICE)
        return result_tensor

    def close(self):
        del self.obs
        del self.data
        del self.rewards
        if self.shmem is not None:
            self.shmem.close()
            self.shmem = None

    def try_read(self):
        assert self.obs
        assert self.data
        assert self.rewards

        return self.rewards[0].ResultType
