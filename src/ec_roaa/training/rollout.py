"""Episode rollout collection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
from torch import Tensor

from ec_roaa.agents.actor import TabularSoftmaxActor
from ec_roaa.envs.risk_alias_corridor import RiskAliasCorridorEnv


@dataclass
class Trajectory:
    """A single episode trajectory."""

    states: List[int] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    next_states: List[int] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    log_probs: List[Tensor] = field(default_factory=list)
    infos: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def total_return(self) -> float:
        """Undiscounted trajectory return."""
        return sum(self.rewards)

    @property
    def discounted_return(self) -> float:
        """Discounted trajectory return (gamma applied during collection)."""
        # We store raw rewards; discounting is done externally if needed.
        return sum(self.rewards)

    @property
    def trajectory_log_prob(self) -> Tensor:
        """Sum of log-probs along the trajectory."""
        return torch.stack(self.log_probs).sum()

    @property
    def has_dangerous_tail_event(self) -> bool:
        return any(info.get("dangerous_tail_event", False) for info in self.infos)


def collect_trajectory(
    env: RiskAliasCorridorEnv,
    actor: TabularSoftmaxActor,
    mask_table: Optional[Tensor] = None,
    gamma: float = 0.99,
) -> Trajectory:
    """Roll out one episode using the (masked) actor policy.

    Parameters
    ----------
    env : RiskAliasCorridorEnv
        The environment (must already be reset or will be reset here).
    actor : TabularSoftmaxActor
    mask_table : Tensor or None
        Shape ``(num_states, num_actions)``.
    gamma : float
        Discount factor (used for discounted return computation).

    Returns
    -------
    Trajectory
    """
    state, _ = env.reset()
    traj = Trajectory()

    done = False
    truncated = False
    while not done and not truncated:
        mask = mask_table[state] if mask_table is not None else None
        action = actor.sample_action(state, mask)
        log_prob = actor.log_prob(state, action, mask)

        next_state, reward, done, truncated, info = env.step(action)

        traj.states.append(state)
        traj.actions.append(action)
        traj.rewards.append(reward)
        traj.next_states.append(next_state)
        traj.dones.append(done)
        traj.log_probs.append(log_prob)
        traj.infos.append(info)

        state = next_state

    return traj


def collect_trajectories(
    env: RiskAliasCorridorEnv,
    actor: TabularSoftmaxActor,
    num_episodes: int,
    mask_table: Optional[Tensor] = None,
    gamma: float = 0.99,
) -> List[Trajectory]:
    """Collect multiple trajectories."""
    return [
        collect_trajectory(env, actor, mask_table, gamma)
        for _ in range(num_episodes)
    ]
