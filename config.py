from pathlib import Path

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FILE = "best_actor.params"
FILE_PATH = Path(FILE)

# Offline imitation data excludes cursor X/Y because they are represented by
# the action history.  The live PPO environment keeps those two values so it
# can convert a relative move into an absolute cursor command.
OBS_DIM = 105 + 20
PPO_OBS_DIM = OBS_DIM + 2
ACTION_DIM = 4
MOVE_DIM = 2
CLICK_DIM = 2
