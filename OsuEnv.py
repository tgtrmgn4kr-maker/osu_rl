import time
from typing import ClassVar

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box, Dict, MultiBinary

from config import DEVICE, PPO_OBS_DIM
from container.ring_buffer import TorchRingQueue
from memory.action_writer import OsuWriter
from memory.obs_reader import OsuReader
from memory.reset_handler import ResetHandler

# Which gotten from the osu! reader
OBS = 17 + 90
TOTAL_OBS = OBS + (4 * 5)  # The observation and the history action
assert TOTAL_OBS == PPO_OBS_DIM


class Osu_Env(gym.Env):
    metadata: ClassVar[dict] = {"render.modes": ["human"]}

    def __init__(self) -> None:
        super().__init__()
        self.__version__ = "0.0.1"

        self.reader = OsuReader()
        self.writer = OsuWriter()
        self.reset_handler = ResetHandler()

        # 17 + 7 * 10 = 87
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(TOTAL_OBS,), dtype=np.float32
        )
        self.action_space = Dict(
            {
                "mouse_pos": Box(
                    low=np.array([-1, -1]),
                    high=np.array([1, 1]),
                    shape=(2,),
                    dtype=np.float32,
                ),
                "click": MultiBinary(2),
            }
        )
        self.screen_width = 512
        self.screen_height = 384
        self.last_actions = TorchRingQueue()
        self.obs_tensor = torch.zeros((TOTAL_OBS,), dtype=torch.float32, device=DEVICE)
        self.reward = torch.tensor([0], dtype=torch.float32, device=DEVICE)

    def step(self, action: torch.Tensor):

        self.act(action)

        self.last_actions.enqueue(action)
        # The element at index 0 is frame id
        self.obs_tensor[:OBS], self.reward = self.reader.read()
        self.obs_tensor[OBS:] = self.last_actions.value

        return self.obs_tensor, self.reward, self.reader.get_done(), {}

    def act(self, action: torch.Tensor):
        self.writer.write(action)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[torch.Tensor, dict]:
        super().reset(seed=seed)
        # Clear the tensors
        self.last_actions.clear()
        self.obs_tensor.zero_()

        self.reader.reset()

        time.sleep(3)

        if self.reset_handler.null_space == 0:
            while not self.reset_handler.first_episode_start:
                print("\rWaiting for the first episode to start...", end="", flush=True)
                time.sleep(1)
        else:
            time.sleep(1)
            self.reset_handler.send_reset_request(self.reader.is_break)

        while self.reset_handler.resetting:
            print("\rWaiting for the reset executed...", end="", flush=True)
            time.sleep(1)

        while not self.reset_handler.reset_completed:
            print("\rWaiting for the reset completed...", end="", flush=True)
            time.sleep(1)

        self.obs_tensor[:OBS] = self.reader.get_obs()
        self.obs_tensor[OBS:] = self.last_actions.value
        print("\rReset request executed!\n", end="", flush=True)
        return self.obs_tensor, {}

    def close(self) -> None:
        self.reader.close()
        self.writer.close()
        self.reset_handler.close()
        super().close()

    def render(self):
        pass
