import torch

from config import CLICK_DIM, DEVICE, MOVE_DIM


class TrajectoryContainer:
    def __init__(self, capacity: int = 1024, state_dim: int = 125):
        self.index = 0

        # If the trajectory is full and the game is not terminal,
        # the last data is used for calculating the delta
        self.capacity = capacity

        self.states = torch.zeros((self.capacity, state_dim), dtype=torch.float32).to(DEVICE)
        self.click = torch.zeros((self.capacity, CLICK_DIM), dtype=torch.bool).to(DEVICE)
        self.move = torch.zeros((self.capacity, MOVE_DIM), dtype=torch.float32).to(DEVICE)
        self.log_probs = torch.zeros((self.capacity, 1), dtype=torch.float32).to(DEVICE)
        self.rewards = torch.zeros((self.capacity, 1), dtype=torch.float32).to(DEVICE)
        self.is_terminals = torch.zeros((self.capacity, 1), dtype=torch.bool).to(DEVICE)
        self.values = torch.zeros((self.capacity, 1), dtype=torch.float32).to(DEVICE)

    @property
    def is_full(self):
        return self.index == self.capacity

    def collect(self):
        if not self.is_full:
            raise RuntimeError("TrajectoryContainer is not full")
        states = self.states.clone()
        click = self.click.clone()
        move = self.move.clone()
        log_probs = self.log_probs.clone()
        rewards = self.rewards.clone()
        is_terminals = self.is_terminals.clone()
        values = self.values.clone()

        self.clear()

        return (
            states,
            click,
            move,
            log_probs,
            rewards,
            is_terminals,
            values,
        )

    def clear(self) -> None:
        self.states.zero_()
        self.click.zero_()
        self.move.zero_()
        self.log_probs.zero_()
        self.rewards.zero_()
        self.is_terminals.zero_()
        self.values.zero_()

        self.index = 0

    def store(
        self,
        states: torch.Tensor,
        click: torch.Tensor,
        move: torch.Tensor,
        log_probs: torch.Tensor,
        rewards: torch.Tensor,
        is_terminals: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        if self.is_full:
            raise RuntimeError("TrajectoryContainer is full")
        self.states[self.index] = states
        self.click[self.index] = click
        self.move[self.index] = move
        self.log_probs[self.index] = log_probs
        self.rewards[self.index] = rewards
        self.is_terminals[self.index] = is_terminals
        self.values[self.index] = values
        self.index += 1
