import torch
from torch import Tensor, nn, optim
from torch.distributions import Bernoulli, Normal

from config import DEVICE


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
        # A parameter must appear in exactly one optimizer.  In particular,
        # shared_net needs gradients from both the actor and critic losses.
        self.optim = optim.Adam(
            [
                {"params": self.shared_net.parameters(), "lr": actor_lr},
                {"params": self.actor.parameters(), "lr": actor_lr},
                {"params": self.critic.parameters(), "lr": critic_lr},
            ]
        )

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
        click_log_prob = click_dist.log_prob(click.to(dtype=torch.float32)).sum(dim=-1)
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
        """Load state dict from a file."""
        self.load_state_dict(torch.load(path, map_location=DEVICE))


class Actor(nn.Module):
    def __init__(self, action_std_init: float) -> None:
        super().__init__()
        if action_std_init <= 0:
            raise ValueError("action_std_init must be greater than zero")
        self.shared_net = nn.Sequential(nn.Linear(256, 128), nn.ReLU())
        self.move_head = nn.Linear(128, 2)
        self.click_head = nn.Linear(128, 2)
        # Learnable log standard deviation for actor head
        self.log_std = nn.Parameter(torch.full((2,), torch.log(torch.tensor(action_std_init)).item()))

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
