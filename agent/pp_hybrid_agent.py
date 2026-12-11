import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from container.trajectory_container import TrajectoryContainer
from policy_synchroniser import Rollout

from .actor_critic_hybrid import ActorCriticHybrid


class PPOHybridAgent:
    def __init__(
        self,
        state_dim: int,
        action_std_init: float,
        actor_lr: float,
        critic_lr: float,
        lmbda: float,
        epochs: int,
        eps_clip: float,
        gamma: float,
        entropy_coef: float,
        buffer_capacity: int,
    ) -> None:
        self.gamma = gamma
        self.epochs = epochs
        self.eps_clip = eps_clip
        self.entropy_coef = entropy_coef

        self.policy = ActorCriticHybrid(state_dim, action_std_init, actor_lr, critic_lr)
        self.loss = nn.MSELoss()
        self.buffer = TrajectoryContainer(buffer_capacity, state_dim)
        self.lmbda = lmbda

    def save(self, path: str):
        self.policy.save(path)

    def update(self, last_state: torch.Tensor) -> dict:
        return self.update_from_rollout(self.buffer.collect(), last_state)

    def update_from_rollout(self, rollout: Rollout, last_state: torch.Tensor) -> dict:
        """Update from a rollout owned by the inference thread."""
        (
            old_states,
            old_click,
            old_move,
            old_log_probs,
            rewards,
            is_terminals,
            old_values,
        ) = rollout

        old_values = old_values.squeeze(-1)
        rewards = rewards.squeeze(-1)
        is_terminals = is_terminals.squeeze(-1).bool()
        old_log_probs = old_log_probs.squeeze(-1)
        last_value = self.policy.criticise(last_state).squeeze(-1)

        deltas = self.compute_delta(
            rewards, old_values, last_value, is_terminals, self.gamma
        )

        gae_advantages = self.compute_gae(deltas, is_terminals, self.gamma, self.lmbda)

        returns = gae_advantages + old_values

        # Normalize advantages while keeping unnormalized returns for the critic.
        advantages = (gae_advantages - gae_advantages.mean()) / (
            gae_advantages.std() + 1e-8
        )

        dataset = TensorDataset(
            old_states,
            old_move,
            old_click,
            old_log_probs,
            advantages,
            returns.detach(),
        )
        dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

        for _ in range(self.epochs):
            for (
                old_states,
                old_move,
                old_click,
                old_log_probs,
                advantages,
                returns,
            ) in dataloader:  # About 2048 / 256 = 8 iterations
                log_probs, entropy, state_values = self.policy.evaluate(
                    old_states, old_move, old_click
                )

                # $r_t = \exp(\frac{\log(\pi_{new}(a_t|s_t))}{\log(\pi_{old}(a_t|s_t))})$

                ratios = torch.exp(log_probs - old_log_probs)

                surr1 = ratios * advantages
                surr2 = (
                    torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip)
                    * advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = self.loss(state_values.squeeze(-1), returns.detach())
                entropy_loss = -self.entropy_coef * entropy.mean()

                loss = actor_loss + 2 * critic_loss + entropy_loss

                self.policy.optim.zero_grad()
                loss.backward()
                self.policy.optim.step()

        return self.policy.state_dict()

    # $\delta_t = r_{t} + \gamma V_{t+1} - V_t$

    def compute_delta(
        self, reward, value, last_value, is_terminals, gamma
    ) -> torch.Tensor:

        deltas = torch.empty_like(reward)

        for t in reversed(range(len(reward))):
            next_value = last_value if t == len(reward) - 1 else value[t + 1]
            if is_terminals[t]:
                deltas[t] = reward[t] - value[t]
            else:
                deltas[t] = reward[t] + gamma * next_value - value[t]
        return deltas

    # $A_t^{GAE(\gamma, \lambda)} = \delta_t + (\gamma\lambda)A_{t+1}^{GAE(\gamma, \lambda)}$

    def compute_gae(self, deltas, is_terminals, gamma, lmbda) -> torch.Tensor:
        advantages = torch.zeros_like(deltas)
        running_advantage = torch.zeros((), device=deltas.device)
        for t in reversed(range(len(deltas))):
            if is_terminals[t]:
                running_advantage = deltas[t]
            else:
                running_advantage = deltas[t] + gamma * lmbda * running_advantage
            advantages[t] = running_advantage
        return advantages
