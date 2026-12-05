from collections import deque

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import DEVICE

if __name__ != "__main__":
    from .data_reader import DataReader
else:
    from data_reader import DataReader


class OsuDataset(Dataset):
    def __init__(self):
        self.data_reader = DataReader()

    def __len__(self):
        return self.data_reader.struct_num

    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        frame, obs, next_action = self.get_5_frame_obs(index)
        return (
            torch.from_numpy(frame).to(DEVICE),
            torch.from_numpy(obs).to(DEVICE),
            torch.from_numpy(next_action).to(DEVICE),
        )

    def get_5_frame_obs(
        self, index: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Use obs_t and action history to predict action_{t+1}."""
        data = self.data_reader.get_flattened_data(index)

        frame_t = data[0]
        frame = np.array([frame_t.astype(np.int64)])
        # obs_t: current observation without frame_id
        obs_t = data[3:108]
        pos_t = data[1:3]
        button_t = data[-2:]
        action_t = np.concat((pos_t, button_t), axis=0)

        # Action is the coordinate of cursor and hit button
        # 2 + 2 = 4
        next_data = self.data_reader.get_flattened_data(index + 1)
        next_action = np.concat((next_data[1:3], next_data[-2:]), axis=0)
        np.clip(next_action, -1.0, 1.0, out=next_action)

        # Use the last 4 actions as history context
        history_actions = deque()
        for i in range(4):
            # t-4, t-3, t-2, t-1
            data = self.data_reader.get_flattened_data(index - 4 + i)

            prev_action = np.concat((data[1:3], data[-2:]), axis=0)
            np.clip(prev_action, -1.0, 1.0, out=prev_action)
            history_actions.append(prev_action)

        # obs: obs_t + action_t-4, t-3, t-2, t-1, t
        obs = np.concat((obs_t, *history_actions, action_t), axis=0)

        return frame, obs, next_action


dataloader = DataLoader(OsuDataset(), batch_size=1024, shuffle=True)
