import itertools

import torch
from torch import Tensor, nn, optim
from torch.distributions import Bernoulli, Normal
from torch.utils.data import DataLoader, TensorDataset

from config import DEVICE
from container.trajectory_container import TrajectoryContainer


class PPHybridAgent:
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
        self.buffer = TrajectoryContainer(buffer_capacity)
        self.lmbda = lmbda

    def update(self, last_state: torch.Tensor):
        (
            old_states,
            old_click,
            old_move,
            old_log_probs,
            rewards,
            is_terminals,
            old_values,
        ) = self.buffer.collect()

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

                self.policy.actor_optim.zero_grad()
                self.policy.critic_optim.zero_grad()
                loss.backward()
                self.policy.actor_optim.step()
                self.policy.critic_optim.step()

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


class ActorCriticHybrid(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_std_init: float,
        actor_lr: float,
        critic_lr: float,
    ) -> None:
        super().__init__()
        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        # Actor head
        self.actor = Actor(action_std_init)
        # Critic head
        self.critic = Critic()
        # Optimisers
        actor_and_shared_params = itertools.chain(
            self.shared_net.parameters(), self.actor.parameters()
        )
        self.actor_optim = optim.Adam(actor_and_shared_params, lr=actor_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.to(DEVICE)

    def forward(self, state: torch.Tensor) -> tuple[Normal, Bernoulli, Tensor]:
        shared_output = self.shared_net(state)
        move_dist, click_dist = self.actor(shared_output)
        value = self.critic(shared_output)

        return move_dist, click_dist, value

    def act(
        self, state: torch.Tensor
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        """Used in rollout phase: sample actions from the distributions."""
        move_dist, click_dist, value = self.forward(state)
        move = move_dist.sample()
        click = click_dist.sample()
        joint_log_prob = move_dist.log_prob(move).sum(dim=-1) + click_dist.log_prob(
            click
        ).sum(dim=-1)

        return move.detach(), click.detach(), joint_log_prob.detach(), value.detach()

    def evaluate(self, state: Tensor, move: Tensor, click: Tensor):
        """Used in update phase: evaluate the log probabilities and entropy of the actions."""
        move_dist, click_dist, value = self.forward(state)
        move_log_prob = move_dist.log_prob(move).sum(dim=-1)
        click_log_prob = click_dist.log_prob(click).sum(dim=-1)
        joint_log_prob = move_log_prob + click_log_prob
        joint_entropy = move_dist.entropy().sum(dim=-1) + click_dist.entropy().sum(
            dim=-1
        )

        return joint_log_prob, joint_entropy, value

    def criticise(self, state: Tensor) -> Tensor:
        """Used in update phase: evaluate the critic's value."""
        with torch.no_grad():
            return self.critic(self.shared_net(state))

    def save(self, path: str):
        torch.save(self.state_dict(), path)

    def load(self, path: str):
        self.load_state_dict(torch.load(path))


class Actor(nn.Module):
    def __init__(self, action_std_init: float) -> None:
        super().__init__()
        self.shared_net = nn.Sequential(nn.Linear(256, 128), nn.ReLU())
        self.move_head = nn.Linear(128, 2)
        self.click_head = nn.Linear(128, 2)
        # Learnable log standard deviation for actor head
        self.log_std = nn.Parameter(
            torch.full((2,), fill_value=torch.log(torch.tensor(action_std_init)).item())
        )

    def forward(self, state: torch.Tensor) -> tuple[Normal, Bernoulli]:
        shared_state = self.shared_net(state)

        # Continuous action distribution
        move_mu = self.move_head(shared_state)
        action_std = torch.exp(self.log_std)
        move_dist = Normal(move_mu, action_std)

        # Binary action distribution
        click_prob = torch.sigmoid(self.click_head(shared_state))
        click_dist = Bernoulli(click_prob)

        return move_dist, click_dist


class Critic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, shared_output: torch.Tensor):
        return self.net(shared_output)
