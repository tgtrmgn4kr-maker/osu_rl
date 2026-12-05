from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from config import ACTION_DIM, DEVICE, MOVE_DIM, PPO_OBS_DIM
from data_train.data_reader import DataReader

HISTORY_ACTIONS = 5
ACTION_HISTORY_DIM = HISTORY_ACTIONS * ACTION_DIM
OBSERVATION_DIM = PPO_OBS_DIM - ACTION_HISTORY_DIM


class PPOBehaviorCloningDataset(Dataset[tuple[Tensor, Tensor]]):
    """Convert recorded frames into PPO states and demonstrated actions."""

    def __init__(self, reader: DataReader | None = None) -> None:
        self.data_reader = reader if reader is not None else DataReader()
        self._owns_reader = reader is None
        self.frame_count = max(0, self.data_reader.struct_num - 1)

    def __len__(self) -> int:
        return self.frame_count

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if index < 0 or index >= self.frame_count:
            raise IndexError(f"frame index out of range: {index}")

        current_data = self.data_reader.get_flattened_data(index)
        next_data = self.data_reader.get_flattened_data(index + 1)

        history_start = index - HISTORY_ACTIONS + 1
        action_history = [
            self._get_recorded_action(self.data_reader.get_flattened_data(frame_index))
            if frame_index >= 0
            else np.zeros(ACTION_DIM, dtype=np.float32)
            for frame_index in range(history_start, index + 1)
        ]

        observation = np.concatenate(
            (
                current_data[1 : OBSERVATION_DIM + 1],
                *action_history,
            )
        ).astype(np.float32, copy=False)

        demonstrated_action = self._get_recorded_action(next_data)
        demonstrated_action[:MOVE_DIM] -= current_data[1 : 1 + MOVE_DIM]

        if observation.size != PPO_OBS_DIM:
            raise ValueError(
                f"expected a {PPO_OBS_DIM}-value PPO observation, "
                f"got {observation.size}"
            )

        return torch.from_numpy(observation).to(DEVICE), torch.from_numpy(
            demonstrated_action
        ).to(DEVICE)

    @staticmethod
    def _get_recorded_action(
        frame_data: np.ndarray[Any, np.dtype[np.float32]],
    ) -> np.ndarray[Any, np.dtype[np.float32]]:
        action = np.concatenate((frame_data[1:3], frame_data[-2:])).astype(
            np.float32, copy=False
        )
        np.clip(action[:MOVE_DIM], -1.0, 1.0, out=action[:MOVE_DIM])
        return action

    def close(self) -> None:
        if self._owns_reader:
            self.data_reader.close()
