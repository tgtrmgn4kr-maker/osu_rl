import threading

import torch

from agent import ActorCriticHybrid, PPOHybridAgent
from config import DEVICE, PPO_OBS_DIM
from container.trajectory_container import TrajectoryContainer
from OsuEnv import Osu_Env
from policy_synchroniser import PolicySynchroniser, clone_state_dict

count = 0


def train_on_policy_agent(
    agent: PPOHybridAgent,
    sync: PolicySynchroniser,
    stop_event: threading.Event,
) -> None:
    """Train only on snapshots supplied by the inference owner of Osu_Env."""
    while not stop_event.is_set():
        job = sync.wait_for_rollout(stop_event)
        if job is None:
            return
        rollout, last_state, policy_state = job
        # PPO must start its update from the same policy that produced the
        # rollout, not from a newer policy that may already be in inference.
        agent.policy.load_state_dict(policy_state)
        sync.publish_weights(agent.update_from_rollout(rollout, last_state))


def model_inference(
    model: ActorCriticHybrid,
    env: Osu_Env,
    sync: PolicySynchroniser,
    num_updates: int,
    rollout_steps: int,
    stop_event: threading.Event,
) -> None:
    """Keep osu! running while a separate thread trains completed rollouts.

    During an update we continue to infer with the previous frozen policy, but
    deliberately discard those transition records.  Collecting them for the
    next update would make PPO off-policy once the new weights are installed.
    """

    global count

    buffer = TrajectoryContainer(rollout_steps, PPO_OBS_DIM)
    action_tensor = torch.zeros((4,), dtype=torch.float32, device=DEVICE)
    state, _ = env.reset()
    completed_updates = 0
    collecting = True

    model.eval()
    while not stop_event.is_set():
        if not collecting:
            result = sync.take_weights()
            if result is not None:
                weights, version = result
                model.load_state_dict(weights)
                completed_updates += 1
                print(f"Applied PPO policy version {version}")
                if completed_updates >= num_updates:
                    return
                collecting = True

        # Osu_Env reuses its observation tensor; keep this exact frame for
        # action selection and, when enabled, trajectory storage.
        current_state = state.detach().clone()
        with torch.no_grad():
            relative_move, click, log_prob, value = model.act(current_state)
        action_tensor[:2] = (relative_move + current_state[:2]).clamp(-1, 1)
        action_tensor[2:] = click
        next_state, reward, done, _ = env.step(action_tensor)

        count += 1

        if not count % 10:
            print(
                f"Current cursor: ({current_state[0]:.3f}, {current_state[1]:.3f}), predict: ({relative_move[0]:.3f}, {relative_move[1]:.3f})"
            )

        if collecting:
            buffer.store(
                current_state,
                click,
                action_tensor[:2] - current_state[:2],  # The true move
                log_prob,
                reward,
                done,
                value,
            )

        if bool(done.item()):
            state, _ = env.reset()
        else:
            state = next_state.detach().clone()

        if collecting and buffer.is_full:
            sync.publish_rollout(
                buffer.collect(), state, clone_state_dict(model.state_dict())
            )
            collecting = False
