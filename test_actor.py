import time
from pathlib import Path

import torch

from actor import Actor
from config import DEVICE, FILE, FILE_PATH, OBS_DIM
from container.ring_buffer import TorchRingQueue
from data_train.dataset import dataloader
from memory.action_writer import OsuWriter
from memory.obs_reader import OsuReader


def main() -> None:
    reader = OsuReader()
    writer = OsuWriter()
    last_frames_actions = TorchRingQueue()
    actor = Actor(OBS_DIM).to(DEVICE)
    best_file_name = ".\\models\\best_completely_model.params"

    file_path = Path(best_file_name)
    if file_path.is_file():
        actor.load_state_dict(torch.load(best_file_name, map_location=DEVICE))
        print("Loaded")

    assert file_path.is_file(), "There is no model to load"

    count = 0

    last_frame_id = None

    actor.eval()
    while True:
        try:
            with torch.no_grad():
                obs = reader.get_obs()  # 105

                frame_id = obs[0].int().item()

                if last_frame_id is not None:
                    # Waiting for the next frame to be detected
                    if frame_id == last_frame_id:
                        time.sleep(0.001)
                        continue

                    # When game is completed or failed, clear the action history queue
                    if frame_id < last_frame_id:
                        last_frames_actions.clear()
                        print("Game over")

                # Updates when a new frame is detected
                last_frame_id = frame_id

                obs_t = obs[3:]  # remove frame_id; only keep observation features
                # recent action history (t-4, t-3, t-2, t-1, t)
                action_history = last_frames_actions.value  # 20

                all_obs = torch.cat((obs_t, action_history), dim=0)
                next_action = actor(all_obs)

                last_frames_actions.enqueue(next_action)

                writer.write(next_action.cpu())  # 寫入shared memory

            if not count % 100:
                print("obs range:", obs[1:].min().item(), obs[1:].max().item())
                print("Max item:", obs[1:].argmin().item(), obs[1:].argmax().item())
                print()
            if next_action[2:].any():
                print("Hit")
            count += 1

        except KeyboardInterrupt:
            reader.close()
            writer.close()
            return


def test_by_file():
    file_path = FILE_PATH
    actor = Actor(OBS_DIM).to(DEVICE)  # 109 + 16

    if file_path.is_file():
        actor.load_state_dict(torch.load(FILE))

    actor.test(100, dataloader)


if __name__ == "__main__":
    main()
