import copy
import threading
from pathlib import Path

from agent import PPOHybridAgent
from config import PPO_OBS_DIM
from OsuEnv import Osu_Env
from policy_synchroniser import PolicySynchroniser
from train_PPO import model_inference, train_on_policy_agent


def main():
    state_dict = Path("models/model.pt")
    # Arguments
    stop_event = threading.Event()
    osu_env = Osu_Env()
    agent = PPOHybridAgent(
        state_dim=PPO_OBS_DIM,
        action_std_init=0.5,
        actor_lr=1e-4,
        critic_lr=1e-4,
        gamma=0.99,
        lmbda=0.95,
        epochs=10,
        eps_clip=0.2,
        entropy_coef=0.01,
        buffer_capacity=1024,
    )
    if state_dict.is_file():
        agent.policy.load(str(state_dict))
        print("Loaded model from file.")
    inference_model = copy.deepcopy(agent.policy)
    sync = PolicySynchroniser()
    training_thread = threading.Thread(
        target=train_on_policy_agent,
        args=(agent, sync, stop_event),
        name="ppo-training",
    )
    try:
        training_thread.start()
        model_inference(
            inference_model,
            osu_env,
            sync,
            num_updates=1000,
            rollout_steps=1024,
            stop_event=stop_event,
        )
    except KeyboardInterrupt:
        print("\nKeyboard interrupt detected. Exiting...")
        stop_event.set()
    finally:
        stop_event.set()
        sync.close()
        training_thread.join()
        osu_env.close()


if __name__ == "__main__":
    main()
