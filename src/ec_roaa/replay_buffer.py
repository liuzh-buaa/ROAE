"""Simple replay buffer for critic training."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch import Tensor


class ReplayBuffer:
    """Fixed-capacity ring-buffer storing (s, a, r, s', done) transitions.

    Parameters
    ----------
    capacity : int
        Maximum number of transitions.
    num_states : int
        Number of states (for visit counting). If 0, visit counting is disabled.
    num_actions : int
        Number of actions (for visit counting).
    """

    def __init__(
        self,
        capacity: int,
        num_states: int = 0,
        num_actions: int = 0,
    ) -> None:
        self.capacity = capacity
        self.states = np.zeros(capacity, dtype=np.int64)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros(capacity, dtype=np.int64)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self._size = 0
        self._pos = 0

        # Visit counts (cumulative, not ring-buffered)
        self._track_visits = num_states > 0 and num_actions > 0
        if self._track_visits:
            self.visit_counts = np.zeros((num_states, num_actions), dtype=np.int64)
        else:
            self.visit_counts = None

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        """Store a single transition."""
        self.states[self._pos] = state
        self.actions[self._pos] = action
        self.rewards[self._pos] = reward
        self.next_states[self._pos] = next_state
        self.dones[self._pos] = float(done)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        if self._track_visits:
            self.visit_counts[state, action] += 1

    def get_visit_count(self, state: int, action: int) -> int:
        """Return cumulative visit count for (state, action)."""
        if self.visit_counts is not None:
            return int(self.visit_counts[state, action])
        return 0

    def sample(
        self, batch_size: int, rng: np.random.Generator | None = None
    ) -> Dict[str, Tensor]:
        """Sample a random batch of transitions.

        Parameters
        ----------
        batch_size : int
            Number of transitions to sample.
        rng : np.random.Generator or None
            Random generator for reproducibility.  Falls back to default.

        Returns
        -------
        dict[str, Tensor]
            Keys: ``states``, ``actions``, ``rewards``, ``next_states``, ``dones``.
        """
        if rng is None:
            rng = np.random.default_rng()
        idx = rng.integers(0, self._size, size=batch_size)
        return {
            "states": torch.from_numpy(self.states[idx]),
            "actions": torch.from_numpy(self.actions[idx]),
            "rewards": torch.tensor(self.rewards[idx], dtype=torch.float32),
            "next_states": torch.from_numpy(self.next_states[idx]),
            "dones": torch.tensor(self.dones[idx], dtype=torch.float32),
        }
