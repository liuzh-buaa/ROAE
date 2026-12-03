"""Base agent interface for all methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set

import logging
import math

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical

from ec_roaa.agents.actor import TabularSoftmaxActor
from ec_roaa.agents.masks import BaseMasker, NoMasker
from ec_roaa.agents.qr_critic import QuantileCriticEnsemble
from ec_roaa.envs.risk_alias_corridor import RiskAliasCorridorEnv, RIGHT_LIKE_ACTIONS
from ec_roaa.replay_buffer import ReplayBuffer
from ec_roaa.training.rollout import Trajectory

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Common interface for the four main methods.

    Subclasses must set:
    - ``self.actor``
    - ``self.masker``
    - ``self.ensemble``  (may be None for risk_neutral if desired, but we
      always create one so the trainer loop is uniform)
    """

    def __init__(
        self,
        env: RiskAliasCorridorEnv,
        *,
        actor_lr: float,
        entropy_coef: float,
        num_quantiles: int,
        ensemble_size: int,
        critic_lr: float,
        replay_capacity: int,
        gamma: float,
        alpha: float,
        risk_state_indices: Set[int],
        bootstrap: bool = False,
    ) -> None:
        self.env = env
        self.gamma = gamma
        self.alpha = alpha
        self.entropy_coef = entropy_coef
        self.risk_state_indices = risk_state_indices

        # Actor
        self.actor = TabularSoftmaxActor(env.num_states, env.num_actions)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr
        )

        # Critic ensemble
        self.ensemble = QuantileCriticEnsemble(
            num_states=env.num_states,
            num_actions=env.num_actions,
            num_quantiles=num_quantiles,
            ensemble_size=ensemble_size,
            lr=critic_lr,
            bootstrap=bootstrap,
        )

        # Replay buffer
        self.replay = ReplayBuffer(
            replay_capacity,
            num_states=env.num_states,
            num_actions=env.num_actions,
        )
        self._rng = np.random.default_rng(0)

        # Masker — subclasses override
        cand = list(range(RIGHT_LIKE_ACTIONS[0], RIGHT_LIKE_ACTIONS[-1] + 1))
        self.masker: BaseMasker = NoMasker(
            env.num_states, env.num_actions, cand,
        )

        # CVaR actor update diagnostics
        self._cvar_update_count = 0
        self._cvar_standard_count = 0
        self._cvar_fallback_count = 0
        self._cvar_allequal_count = 0
        self._cvar_partial_degen_count = 0

    def to(self, device: torch.device) -> "BaseAgent":
        """Move actor and critic ensemble to *device*."""
        self.actor = self.actor.to(device)
        self.ensemble.to(device)
        # Rebuild actor optimizer so its state tracks the new device
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.actor_optimizer.defaults["lr"]
        )
        return self

    @property
    def mask_table(self) -> Tensor:
        return self.masker.mask_table

    def store_transitions(self, trajectories: List[Trajectory]) -> None:
        """Add all transitions from trajectories into the replay buffer."""
        for traj in trajectories:
            for s, a, r, ns, d in zip(
                traj.states, traj.actions, traj.rewards,
                traj.next_states, traj.dones,
            ):
                self.replay.add(s, a, r, ns, d)

    def update_critic(
        self, batch_size: int, num_updates: int, kappa: float
    ) -> float:
        """Run multiple critic gradient steps from replay buffer."""
        if len(self.replay) < batch_size:
            return 0.0
        total = 0.0
        for _ in range(num_updates):
            if self.ensemble.bootstrap:
                # Each member gets its own minibatch for diversity
                batches = [
                    self.replay.sample(batch_size, rng=self._rng)
                    for _ in range(self.ensemble.ensemble_size)
                ]
                loss = self.ensemble.update(
                    batches[0], self.actor, self.masker.mask_table,
                    self.gamma, kappa, per_member_batches=batches,
                )
            else:
                batch = self.replay.sample(batch_size, rng=self._rng)
                loss = self.ensemble.update(
                    batch, self.actor, self.masker.mask_table, self.gamma, kappa
                )
            total += loss
        return total / num_updates

    @abstractmethod
    def update_actor(self, trajectories: List[Trajectory]) -> float:
        """Update the actor from collected trajectories. Return scalar loss."""

    def update_mask(self, min_visits: int = 0) -> None:
        """Update the action mask from current critic estimates."""
        visit_counts = self.replay.visit_counts if self.replay.visit_counts is not None else None
        self.masker.update(self.ensemble, visit_counts=visit_counts, min_visits=min_visits)

    def _compute_entropy_bonus(self, trajectories: List[Trajectory]) -> Tensor:
        """Mean per-step entropy across trajectories (vectorized)."""
        all_states = []
        for traj in trajectories:
            all_states.extend(traj.states)
        if not all_states:
            return torch.tensor(0.0, device=self.actor.logits.device)
        dev = self.actor.logits.device
        states_t = torch.tensor(all_states, dtype=torch.long, device=dev)
        logits = self.actor.logits[states_t]  # (N, A)
        mask_vals = self.masker.mask_table[states_t.cpu()].to(dev)
        logits = logits + torch.log(mask_vals)
        return Categorical(logits=logits).entropy().mean()

    def _cvar_policy_loss(self, trajectories: List[Trajectory]) -> Tensor:
        """Compute CVaR policy gradient loss with degenerate-tail fallback.

        Standard CVaR gradient: loss = mean(((nu - G)+/alpha) * logp).
        When all tail returns are identical (e.g. all timeouts at -30),
        nu equals the minimum return and all weights become zero, producing
        no gradient.  In that case, fall back to a REINFORCE-style update
        on the worst-alpha-fraction using a global baseline so that any
        trajectory better than the tail still receives gradient signal.
        """
        dev = self.actor.logits.device

        # Defensive: ensure every trajectory has log_probs
        for i, t in enumerate(trajectories):
            if not t.log_probs:
                raise RuntimeError(
                    f"Trajectory {i} has empty log_probs. "
                    "Training trajectories must be collected with gradient tracking."
                )

        returns = torch.tensor(
            [t.total_return for t in trajectories], dtype=torch.float32,
            device=dev,
        )
        log_probs = torch.stack(
            [t.trajectory_log_prob for t in trajectories]
        ).to(dev)

        nu = torch.quantile(returns, self.alpha)
        weights = ((nu - returns).clamp_min(0) / self.alpha).detach()

        n = len(returns)
        k = max(1, math.ceil(n * self.alpha))
        self._cvar_update_count += 1

        # Track partial degeneracy: standard weights are non-zero but sparse
        n_positive = int((weights > 1e-8).sum().item())
        if 0 < n_positive < k:
            self._cvar_partial_degen_count += 1
            logger.debug(
                "CVaR partial degeneracy: %d/%d positive weights (expected ~%d)",
                n_positive, n, k,
            )

        if weights.sum() < 1e-8:
            # Degenerate tail: all returns at or above nu.
            # Select the worst-alpha-fraction, including all ties at the cutoff.
            sorted_returns, _ = torch.sort(returns)
            cutoff = sorted_returns[k - 1]
            tail_mask = returns <= cutoff + 1e-6
            tail_idx = torch.where(tail_mask)[0]

            baseline = returns.mean().detach()
            tail_advantages = (returns[tail_idx] - baseline).detach()

            if tail_advantages.abs().max() < 1e-8:
                # All returns are identical — no distinguishing signal.
                # Entropy bonus is the sole driver of exploration.
                self._cvar_allequal_count += 1
                policy_loss = torch.tensor(0.0, device=dev, requires_grad=False)
                # Attach to graph so .backward() works (via log_probs)
                policy_loss = policy_loss + 0.0 * log_probs.sum()
                logger.debug(
                    "CVaR all-equal: nu=%.3f, all %d returns identical",
                    nu.item(), n,
                )
            else:
                self._cvar_fallback_count += 1
                policy_loss = -(tail_advantages * log_probs[tail_idx]).mean()
                logger.debug(
                    "CVaR fallback: nu=%.3f, tail_size=%d/%d, "
                    "baseline=%.3f, adv_range=[%.3f, %.3f]",
                    nu.item(), len(tail_idx), n, baseline.item(),
                    tail_advantages.min().item(),
                    tail_advantages.max().item(),
                )
        else:
            self._cvar_standard_count += 1
            policy_loss = (weights * log_probs).mean()

        return policy_loss
