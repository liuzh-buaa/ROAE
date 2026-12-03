"""Evaluation routines."""

from __future__ import annotations

from typing import Dict, List, Optional, Set

import torch
from torch import Tensor

from ec_roaa.agents.actor import TabularSoftmaxActor
from ec_roaa.agents.masks import BaseMasker
from ec_roaa.envs.risk_alias_corridor import RiskAliasCorridorEnv
from ec_roaa.metrics import compute_all_metrics
from ec_roaa.training.rollout import Trajectory, collect_trajectory


def evaluate(
    env: RiskAliasCorridorEnv,
    actor: TabularSoftmaxActor,
    masker: BaseMasker,
    num_episodes: int,
    risk_state_indices: Set[int],
    alpha: float = 0.1,
    epsilon_rho: float = 0.5,
) -> Dict[str, float]:
    """Run evaluation episodes and compute all metrics.

    Parameters
    ----------
    env : RiskAliasCorridorEnv
    actor : TabularSoftmaxActor
    masker : BaseMasker
    num_episodes : int
    risk_state_indices : set[int]
    alpha : float
    epsilon_rho : float

    Returns
    -------
    dict[str, float]
        All metrics from compute_all_metrics.
    """
    mask_table = masker.mask_table
    trajectories: List[Trajectory] = []

    with torch.no_grad():
        for _ in range(num_episodes):
            traj = collect_trajectory(env, actor, mask_table)
            trajectories.append(traj)

    return compute_all_metrics(
        trajectories, masker, risk_state_indices, alpha, epsilon_rho
    )
