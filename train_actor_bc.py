import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from agent.actor_critic_hybrid import ActorCriticHybrid
from config import DEVICE, PPO_OBS_DIM
from data_train.ppo_dataset import PPOBehaviorCloningDataset


def train_actor(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    output_path: Path,
) -> None:
    dataset = PPOBehaviorCloningDataset()
    if not len(dataset):
        dataset.close()
        raise ValueError("the training data must contain at least two frames")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    policy = ActorCriticHybrid(
        state_dim=PPO_OBS_DIM,
        action_std_init=0.5,
        actor_lr=learning_rate,
        critic_lr=learning_rate,
    )
    state_dict = Path("models/model.pt")
    if state_dict.is_file():
        policy.load(str(state_dict))
    policy.train()

    policy.to(DEVICE)

    actor_optimizer = torch.optim.Adam(
        [*policy.shared_net.parameters(), *policy.actor.parameters()],
        lr=learning_rate,
    )

    try:
        for epoch in range(epochs):
            total_loss = 0.0
            sample_count = 0

            for states, actions in loader:

                move_dist, click_dist, _ = policy(states)

                move_loss = -move_dist.log_prob(actions[:, :2]).sum(dim=-1).mean()
                click_loss = -click_dist.log_prob(actions[:, 2:]).sum(dim=-1).mean()
                loss = move_loss + click_loss

                actor_optimizer.zero_grad()
                loss.backward()
                actor_optimizer.step()

                batch_count = states.shape[0]
                total_loss += loss.item() * batch_count
                sample_count += batch_count

            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(policy.state_dict(), output_path)
            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"mean behavior-cloning loss: {total_loss / sample_count:.6f}"
            )
            print(f"Saved PPO policy to {output_path}")
    finally:
        dataset.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Behavior-clone the PPO actor from recorded osu! frames."
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, default=Path("models/model.pt"))
    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be greater than zero")
    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be greater than zero")

    train_actor(args.epochs, args.batch_size, args.learning_rate, args.output)


if __name__ == "__main__":
    main()
