"""Tabular softmax actor for the GridWorld experiment."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Categorical


class TabularSoftmaxActor(nn.Module):
    """Tabular policy with learnable logits and optional soft masking.

    Parameters
    ----------
    num_states : int
        Number of discrete states.
    num_actions : int
        Number of discrete actions.
    """

    def __init__(self, num_states: int, num_actions: int) -> None:
        super().__init__()
        self.num_states = num_states
        self.num_actions = num_actions
        # Initialize logits to zero (uniform policy)
        self.logits = nn.Parameter(torch.zeros(num_states, num_actions))

    def _masked_logits(self, state: int, mask: Tensor | None = None) -> Tensor:
        """Return logits for *state*, adjusted by log(mask) if provided.

        Parameters
        ----------
        state : int
            Flat state index.
        mask : Tensor or None
            Shape ``(num_actions,)`` with values in {eta, 1}.
        """
        l = self.logits[state]  # (num_actions,)
        if mask is not None:
            l = l + torch.log(mask.to(l.device))
        return l

    def action_distribution(
        self, state: int, mask: Tensor | None = None
    ) -> Categorical:
        """Return the (masked) categorical distribution for *state*."""
        return Categorical(logits=self._masked_logits(state, mask))

    def sample_action(self, state: int, mask: Tensor | None = None) -> int:
        """Sample one action from the (masked) policy."""
        dist = self.action_distribution(state, mask)
        return int(dist.sample().item())

    def log_prob(
        self, state: int, action: int, mask: Tensor | None = None
    ) -> Tensor:
        """Log-probability of *action* under the (masked) policy at *state*."""
        dist = self.action_distribution(state, mask)
        return dist.log_prob(torch.tensor(action, device=self.logits.device))

    def entropy(self, state: int, mask: Tensor | None = None) -> Tensor:
        """Shannon entropy of the (masked) policy at *state*."""
        dist = self.action_distribution(state, mask)
        return dist.entropy()
