"""Main training loop for all methods."""

from __future__ import annotations

import csv
import logging
import os
from typing import Any, Dict, List, Optional, Set

import torch

from ec_roaa.agents.base import BaseAgent
from ec_roaa.envs.risk_alias_corridor import RiskAliasCorridorEnv
from ec_roaa.metrics import compute_mask_diagnostics
from ec_roaa.training.evaluate import evaluate
from ec_roaa.training.rollout import collect_trajectories

logger = logging.getLogger(__name__)


def train(
    agent: BaseAgent,
    env: RiskAliasCorridorEnv,
    *,
    total_updates: int = 400,
    episodes_per_update: int = 32,
    eval_interval: int = 10,
    eval_episodes: int = 1000,
    mask_start_update: int = 100,
    mask_update_interval: int = 1,
    critic_batch_size: int = 256,
    critic_updates_per_actor: int = 50,
    critic_target_update_interval: int = 20,
    kappa: float = 1.0,
    risk_state_indices: Optional[Set[int]] = None,
    alpha: float = 0.1,
    epsilon_rho: float = 1.0,
    diagnostics_dir: Optional[str] = None,
    ensemble_quantile_q: float = 1.0,
    min_visits_per_state_action: int = 0,
    seed: int = 0,
    method: str = "",
) -> List[Dict[str, Any]]:
    """Run the full training loop.

    Parameters
    ----------
    agent : BaseAgent
        One of the four method agents.
    env : RiskAliasCorridorEnv
    total_updates : int
    episodes_per_update : int
    eval_interval : int
    eval_episodes : int
    mask_start_update : int
    mask_update_interval : int
    critic_batch_size : int
    critic_updates_per_actor : int
    critic_target_update_interval : int
    kappa : float
    risk_state_indices : set[int] or None
    alpha : float
    epsilon_rho : float
    seed : int
    method : str

    Returns
    -------
    list[dict]
        Per-evaluation-point metrics records.
    """
    if risk_state_indices is None:
        risk_state_indices = {
            env.state_to_index(pos) for pos in env.risk_states
        }

    if diagnostics_dir is not None:
        diag_path = os.path.join(diagnostics_dir, "mask_diagnostics.csv")
        if os.path.exists(diag_path):
            os.remove(diag_path)

    all_metrics: List[Dict[str, Any]] = []
    total_episodes = 0

    # Initial evaluation before any training (update=0)
    init_metrics = evaluate(
        env, agent.actor, agent.masker,
        num_episodes=eval_episodes,
        risk_state_indices=risk_state_indices,
        alpha=alpha,
        epsilon_rho=epsilon_rho,
    )
    init_metrics["update"] = 0
    init_metrics["total_episodes"] = 0
    init_metrics["actor_loss"] = 0.0
    init_metrics["critic_loss"] = 0.0
    init_metrics["seed"] = seed
    init_metrics["method"] = method
    if risk_state_indices:
        stds = []
        for s in risk_state_indices:
            cvars = agent.ensemble.compute_action_cvars(s, alpha)
            stds.append(cvars.std(dim=0).mean().item())
        init_metrics["ensemble_cvar_std"] = sum(stds) / len(stds)
    all_metrics.append(init_metrics)
    logger.info(
        "update=0  mean_ret=%.2f  cvar=%.2f  cat_rate=%.3f  (initial)",
        init_metrics["mean_return"],
        init_metrics["cvar_0.1_return"],
        init_metrics["catastrophe_rate"],
    )

    for update in range(total_updates):
        # 1. Update mask (if applicable and past warmup)
        if (
            update >= mask_start_update
            and update % mask_update_interval == 0
        ):
            agent.update_mask(min_visits=min_visits_per_state_action)

        # 2. Collect trajectories
        trajectories = collect_trajectories(
            env, agent.actor, episodes_per_update,
            mask_table=agent.mask_table,
            gamma=agent.gamma,
        )
        total_episodes += episodes_per_update

        # 3. Store transitions in replay buffer
        agent.store_transitions(trajectories)

        # 4. Update actor
        actor_loss = agent.update_actor(trajectories)

        # 5. Update critic ensemble
        critic_loss = agent.update_critic(
            critic_batch_size, critic_updates_per_actor, kappa
        )

        # Sync target networks periodically
        if (update + 1) % critic_target_update_interval == 0:
            agent.ensemble.sync_targets()

        # 6. Periodic evaluation
        if (update + 1) % eval_interval == 0:
            metrics = evaluate(
                env, agent.actor, agent.masker,
                num_episodes=eval_episodes,
                risk_state_indices=risk_state_indices,
                alpha=alpha,
                epsilon_rho=epsilon_rho,
            )
            metrics["update"] = update + 1
            metrics["total_episodes"] = total_episodes
            metrics["actor_loss"] = actor_loss
            metrics["critic_loss"] = critic_loss
            metrics["seed"] = seed
            metrics["method"] = method

            # Log ensemble CVaR std at risk states
            if risk_state_indices:
                stds = []
                for s in risk_state_indices:
                    cvars = agent.ensemble.compute_action_cvars(s, alpha)
                    stds.append(cvars.std(dim=0).mean().item())
                metrics["ensemble_cvar_std"] = sum(stds) / len(stds)

            all_metrics.append(metrics)

            logger.info(
                "update=%d  mean_ret=%.2f  cvar=%.2f  cat_rate=%.3f  "
                "unsafe_mask=%.3f  recall=%.3f  asr=%.3f",
                update + 1,
                metrics["mean_return"],
                metrics["cvar_0.1_return"],
                metrics["catastrophe_rate"],
                metrics["unsafe_mask_rate"],
                metrics["risk_equivalent_recall"],
                metrics["soft_action_space_ratio"],
            )

            # Write mask diagnostics CSV if requested
            if diagnostics_dir is not None:
                diag_rows = compute_mask_diagnostics(
                    agent.masker, agent.ensemble, agent.actor,
                    risk_state_indices, agent.replay,
                    env=env,
                    alpha=alpha,
                    ensemble_quantile_q=ensemble_quantile_q,
                )
                for row in diag_rows:
                    row["update"] = update + 1
                    row["seed"] = seed
                    row["method"] = method
                _append_diagnostics_csv(diagnostics_dir, diag_rows)

    return all_metrics


def _append_diagnostics_csv(
    diagnostics_dir: str,
    rows: List[Dict[str, Any]],
) -> None:
    """Append mask diagnostics rows to mask_diagnostics.csv."""
    if not rows:
        return
    path = os.path.join(diagnostics_dir, "mask_diagnostics.csv")
    write_header = not os.path.exists(path)
    keys = list(rows[0].keys())
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
