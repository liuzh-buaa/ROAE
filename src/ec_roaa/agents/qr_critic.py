"""Tabular quantile critic ensemble for the GridWorld experiment."""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Categorical

from ec_roaa.risk_utils import cvar_from_quantiles, quantile_huber_loss


class TabularQuantileCritic(nn.Module):
    """Single tabular quantile critic.

    Stores a learnable ``(num_states, num_actions, num_quantiles)`` table.

    Parameters
    ----------
    num_states : int
    num_actions : int
    num_quantiles : int
        Number of quantile atoms *N*.
    """

    def __init__(
        self, num_states: int, num_actions: int, num_quantiles: int
    ) -> None:
        super().__init__()
        self.num_states = num_states
        self.num_actions = num_actions
        self.num_quantiles = num_quantiles
        # Initialise near zero with small noise
        self.quantiles = nn.Parameter(
            torch.randn(num_states, num_actions, num_quantiles) * 0.01
        )

    def forward(
        self, states: Tensor, actions: Optional[Tensor] = None
    ) -> Tensor:
        """Look up quantile values.

        Parameters
        ----------
        states : Tensor
            Long tensor of state indices, shape ``(B,)``.
        actions : Tensor or None
            Long tensor of action indices, shape ``(B,)``.
            If *None*, return quantiles for all actions.

        Returns
        -------
        Tensor
            If *actions* given: ``(B, N)``.
            If *actions* is None: ``(B, num_actions, N)``.
        """
        q = self.quantiles[states]  # (B, A, N)
        if actions is not None:
            # Gather along action dim
            idx = actions.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.num_quantiles)
            q = q.gather(1, idx).squeeze(1)  # (B, N)
        return q


class QuantileCriticEnsemble:
    """Ensemble of independent tabular quantile critics with target networks.

    Parameters
    ----------
    num_states : int
    num_actions : int
    num_quantiles : int
    ensemble_size : int
    lr : float
        Learning rate for each member.
    bootstrap : bool
        If True, each member trains on its own independently sampled minibatch
        from the replay buffer, providing data-level diversity.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        num_quantiles: int,
        ensemble_size: int,
        lr: float,
        bootstrap: bool = False,
    ) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.num_quantiles = num_quantiles
        self.ensemble_size = ensemble_size
        self.bootstrap = bootstrap

        # Quantile midpoints: tau_i = (2i+1)/(2N)
        self.taus = (2 * torch.arange(num_quantiles).float() + 1) / (
            2 * num_quantiles
        )

        # Online and target critics
        self.members: List[TabularQuantileCritic] = []
        self.targets: List[TabularQuantileCritic] = []
        self.optimizers: List[torch.optim.Optimizer] = []

        for i in range(ensemble_size):
            critic = TabularQuantileCritic(num_states, num_actions, num_quantiles)
            # Diverse initialization: different scale per member
            with torch.no_grad():
                init_scale = 0.01 * (1.0 + i * 0.5)
                critic.quantiles.data = torch.randn_like(critic.quantiles.data) * init_scale
            target = copy.deepcopy(critic)
            for p in target.parameters():
                p.requires_grad = False
            self.members.append(critic)
            self.targets.append(target)
            self.optimizers.append(torch.optim.Adam(critic.parameters(), lr=lr))

    @property
    def device(self) -> torch.device:
        """Return the device of the ensemble parameters."""
        return self.members[0].quantiles.device

    def to(self, device: torch.device) -> "QuantileCriticEnsemble":
        """Move all members, targets, and taus to *device*."""
        self.taus = self.taus.to(device)
        for i in range(self.ensemble_size):
            self.members[i] = self.members[i].to(device)
            self.targets[i] = self.targets[i].to(device)
            # Rebuild optimiser so its state tracks the new device
            self.optimizers[i] = torch.optim.Adam(
                self.members[i].parameters(), lr=self.optimizers[i].defaults["lr"]
            )
        return self

    def sync_targets(self) -> None:
        """Hard-copy online parameters to target networks."""
        for member, target in zip(self.members, self.targets):
            target.load_state_dict(member.state_dict())

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def update(
        self,
        batch: Dict[str, Tensor],
        actor: "TabularSoftmaxActor",  # noqa: F821
        mask_table: Optional[Tensor],
        gamma: float,
        kappa: float,
        per_member_batches: Optional[List[Dict[str, Tensor]]] = None,
    ) -> float:
        """One gradient step on every ensemble member.

        Parameters
        ----------
        batch : dict
            Keys: ``states`` (B,), ``actions`` (B,), ``rewards`` (B,),
            ``next_states`` (B,), ``dones`` (B,) (float 0/1).
            Used when ``per_member_batches`` is None.
        actor : TabularSoftmaxActor
            Current actor used to sample next actions.
        mask_table : Tensor or None
            Shape ``(num_states, num_actions)`` mask values in {eta, 1}.
            None means no masking.
        gamma : float
            Discount factor.
        kappa : float
            Huber loss threshold.
        per_member_batches : list[dict] or None
            If provided, each ensemble member trains on its own batch
            (bootstrap mode). Length must equal ``ensemble_size``.

        Returns
        -------
        float
            Mean loss across ensemble members.
        """
        total_loss = 0.0
        dev = self.device
        for idx, (member, target, opt) in enumerate(
            zip(self.members, self.targets, self.optimizers)
        ):
            # Select the batch for this member
            b = per_member_batches[idx] if per_member_batches is not None else batch
            states = b["states"].to(dev)
            actions = b["actions"].to(dev)
            rewards = b["rewards"].to(dev)
            next_states = b["next_states"].to(dev)
            dones = b["dones"].to(dev)
            B = states.shape[0]

            # Sample next actions from current masked actor (vectorized)
            with torch.no_grad():
                next_logits = actor.logits[next_states]  # (B, A)
                if mask_table is not None:
                    next_logits = next_logits + torch.log(
                        mask_table[next_states.cpu()].to(next_logits.device)
                    )
                next_actions = Categorical(logits=next_logits).sample()  # (B,)

            with torch.no_grad():
                target_q = target(next_states, next_actions)  # (B, N)
                y = rewards.unsqueeze(1) + gamma * (1.0 - dones.unsqueeze(1)) * target_q

            pred_q = member(states, actions)  # (B, N)
            loss = quantile_huber_loss(pred_q, y, self.taus, kappa=kappa)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()

        return total_loss / self.ensemble_size

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    def compute_action_means(self, state: int) -> Tensor:
        """Ensemble-mean of mean-return Q(s,a) for each action.

        Returns
        -------
        Tensor
            Shape ``(num_actions,)``
        """
        s = torch.tensor([state], dtype=torch.long, device=self.device)
        means = []
        for member in self.members:
            with torch.no_grad():
                q = member(s)  # (1, A, N)
                means.append(q.mean(dim=-1).squeeze(0))  # (A,)
        return torch.stack(means).mean(dim=0)  # (A,)

    def compute_action_cvars(self, state: int, alpha: float) -> Tensor:
        """Per-member local CVaR for each action.

        Returns
        -------
        Tensor
            Shape ``(ensemble_size, num_actions)``
        """
        s = torch.tensor([state], dtype=torch.long, device=self.device)
        cvars = []
        for member in self.members:
            with torch.no_grad():
                q = member(s).squeeze(0)  # (A, N)
                cvars.append(cvar_from_quantiles(q, alpha))  # (A,)
        return torch.stack(cvars)  # (M, A)
