import threading

import torch

Rollout = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]
StateDict = dict[str, torch.Tensor]


def clone_state_dict(state_dict: StateDict) -> StateDict:
    """Return tensors that will not change while another thread trains."""
    return {name: value.detach().clone() for name, value in state_dict.items()}


class PolicySynchroniser:
    """Exchange one frozen PPO rollout for one updated policy.

    Only the inference loop owns Osu_Env and its shared-memory mappings.  The
    training thread receives copies of rollout tensors and never calls reset,
    step, or writes an osu! action.
    """

    def __init__(self) -> None:
        self._rollout_ready = threading.Event()
        self._weights_ready = threading.Event()
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._rollout: tuple[Rollout, torch.Tensor, StateDict] | None = None
        self._weights: StateDict | None = None
        self.version = 0

    def publish_rollout(
        self,
        rollout: Rollout,
        last_state: torch.Tensor,
        policy_state: StateDict,
    ) -> None:
        """Submit data collected under policy_state to the training thread."""
        with self._lock:
            if self._closed.is_set():
                return
            if self._rollout is not None:
                raise RuntimeError("a rollout is already waiting to be trained")
            self._rollout = (
                rollout,
                last_state.detach().clone(),
                clone_state_dict(policy_state),
            )
            torch.save(policy_state, "models/model.pt")
            self._rollout_ready.set()

    def wait_for_rollout(
        self, stop_event: threading.Event
    ) -> tuple[Rollout, torch.Tensor, StateDict] | None:
        while not stop_event.is_set() and not self._closed.is_set():
            if not self._rollout_ready.wait(timeout=0.1):
                continue
            with self._lock:
                rollout = self._rollout
                self._rollout = None
                self._rollout_ready.clear()
                return rollout
        return None

    def publish_weights(self, state_dict: StateDict) -> None:
        with self._lock:
            if self._closed.is_set():
                return
            self._weights = clone_state_dict(state_dict)
            self.version += 1
            self._weights_ready.set()

    def take_weights(self) -> tuple[StateDict, int] | None:
        if not self._weights_ready.is_set():
            return None
        with self._lock:
            if self._weights is None:
                return None
            weights = self._weights
            version = self.version
            self._weights = None
            self._weights_ready.clear()
            return weights, version

    def close(self) -> None:
        self._closed.set()
        self._rollout_ready.set()
        self._weights_ready.set()
