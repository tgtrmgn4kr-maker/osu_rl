from pathlib import Path

import torch

from actor import Actor
from config import DEVICE, OBS_DIM
from data_train.dataset import dataloader

file_name = ".\\models\\completely_model.params"

best_file_name = ".\\models\\best_completely_model.params"

file_path = Path(best_file_name)

actor = Actor(OBS_DIM, lr=1e-4).to(DEVICE)

if file_path.is_file():
    actor.load_state_dict(torch.load(file_path))

actor.train_with_model_prediction(1000, dataloader, file_name)

torch.save(actor.state_dict(), "actor.params")
