"""EC-ROAA agent: trajectory-level CVaR objective with epistemic-calibrated mask."""

from __future__ import annotations

from typing import List, Set

import torch

from ec_roaa.agents.base import BaseAgent
from ec_roaa.agents.masks import ECROAAMasker
from ec_roaa.envs.risk_alias_corridor import RiskAliasCorridorEnv, RIGHT_LIKE_ACTIONS
from ec_roaa.training.rollout import Trajectory


class ECROAAAgent(BaseAgent):
    """Optimizes trajectory-level CVaR_alpha with EC-ROAA action masking."""

    def __init__(
        self,
        env: RiskAliasCorridorEnv,
        *,
        actor_lr: float = 0.03,
        entropy_coef: float = 0.01,
        num_quantiles: int = 51,
        ensemble_size: int = 5,
        critic_lr: float = 0.01,
        replay_capacity: int = 50000,
        gamma: float = 0.99,
        alpha: float = 0.1,
        risk_state_indices: Set[int] = frozenset(),
        candidate_actions: List[int] = None,
        eta: float = 0.05,
        epsilon_rho: float = 1.0,
        ensemble_quantile_q: float = 1.0,
        reference_selection: str = "lcb_cvar",
        reference_lcb_beta: float = 1.0,
        bootstrap: bool = False,
    ) -> None:
        super().__init__(
            env,
            actor_lr=actor_lr,
            entropy_coef=entropy_coef,
            num_quantiles=num_quantiles,
            ensemble_size=ensemble_size,
            critic_lr=critic_lr,
            replay_capacity=replay_capacity,
            gamma=gamma,
            alpha=alpha,
            risk_state_indices=risk_state_indices,
            bootstrap=bootstrap,
        )
        cand = candidate_actions or list(range(RIGHT_LIKE_ACTIONS[0], RIGHT_LIKE_ACTIONS[-1] + 1))
        self.masker = ECROAAMasker(
            env.num_states, env.num_actions, cand, eta,
            epsilon_rho=epsilon_rho, alpha=alpha,
            ensemble_quantile_q=ensemble_quantile_q,
            risk_states=risk_state_indices,
            reference_selection=reference_selection,
            reference_lcb_beta=reference_lcb_beta,
        )

    def update_actor(self, trajectories: List[Trajectory]) -> float:
        """CVaR policy gradient with EC-ROAA mask."""
        policy_loss = self._cvar_policy_loss(trajectories)

        entropy_bonus = self._compute_entropy_bonus(trajectories)
        loss = policy_loss - self.entropy_coef * entropy_bonus

        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()
        return policy_loss.item()
