"""Shared utilities for loading config and constructing env/agents."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Set

import csv
import os

import numpy as np
import torch
import yaml

from ec_roaa.agents.cvar_nomask import CVaRNoMaskAgent
from ec_roaa.agents.ec_roaa_agent import ECROAAAgent
from ec_roaa.agents.mean_mask import MeanMaskAgent
from ec_roaa.agents.risk_neutral import RiskNeutralAgent
from ec_roaa.envs.risk_alias_corridor import RiskAliasCorridorEnv

METHODS = ["risk_neutral", "cvar_nomask", "mean_mask", "ec_roaa"]


def parse_device(device_str: str) -> torch.device:
    """Parse a device string like 'cpu', 'cuda:0', 'gpu:1' into a torch.device.

    Accepts 'gpu:N' as an alias for 'cuda:N'.
    """
    s = device_str.strip().lower()
    if s.startswith("gpu"):
        s = "cuda" + s[3:]  # gpu:0 -> cuda:0, gpu -> cuda
    return torch.device(s)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def build_env(cfg: Dict) -> RiskAliasCorridorEnv:
    ec = cfg["env"]
    blocked = [tuple(c) for c in ec.get("blocked_cells", [])]
    return RiskAliasCorridorEnv(
        grid_width=ec["grid_width"],
        grid_height=ec["grid_height"],
        start=tuple(ec["start"]),
        goal=tuple(ec["goal"]),
        risk_states=[tuple(s) for s in ec["risk_states"]],
        blocked_cells=blocked if blocked else None,
        max_steps=ec.get("max_episode_steps", ec.get("max_steps", 30)),
        base_step_reward=ec["base_step_reward"],
        goal_bonus=ec["goal_bonus"],
    )


def get_ensemble_size(cfg: Dict, method: str) -> int:
    """Read per-method ensemble_size from config, with fallback."""
    critic = cfg["critic"]
    key = f"{method}_ensemble_size"
    if key in critic:
        return critic[key]
    # Fallback to shared key for backward compatibility
    return critic["ensemble_size"]


def build_agent(method: str, env: RiskAliasCorridorEnv, cfg: Dict,
                risk_state_indices: Set[int]):
    """Construct the appropriate agent from config."""
    common = dict(
        actor_lr=cfg["actor"]["lr"],
        entropy_coef=cfg["actor"]["entropy_coef"],
        num_quantiles=cfg["critic"]["num_quantiles"],
        ensemble_size=get_ensemble_size(cfg, method),
        critic_lr=cfg["critic"]["lr"],
        replay_capacity=cfg["critic"]["replay_capacity"],
        gamma=cfg["training"]["gamma"],
        alpha=cfg["training"]["alpha"],
        risk_state_indices=risk_state_indices,
        candidate_actions=cfg["mask"]["candidate_actions"],
        eta=cfg["mask"].get("eta", 0.05),
        bootstrap=cfg["critic"].get("bootstrap", False),
    )

    if method == "risk_neutral":
        return RiskNeutralAgent(env, **common)
    elif method == "cvar_nomask":
        return CVaRNoMaskAgent(env, **common)
    elif method == "mean_mask":
        mm_common = {**common, "eta": cfg["mask"].get("mean_mask_eta", common["eta"])}
        return MeanMaskAgent(env, epsilon_q=cfg["mask"]["epsilon_q"], **mm_common)
    elif method == "ec_roaa":
        ec_common = {**common, "eta": cfg["mask"].get("ec_roaa_eta", common["eta"])}
        return ECROAAAgent(
            env,
            epsilon_rho=cfg["mask"]["epsilon_rho"],
            ensemble_quantile_q=cfg["mask"]["ensemble_quantile_q"],
            reference_selection=cfg["mask"].get("reference_selection", "lcb_cvar"),
            reference_lcb_beta=cfg["mask"].get("reference_lcb_beta", 1.0),
            **ec_common,
        )
    else:
        raise ValueError(f"Unknown method: {method}")


def save_metrics_csv(metrics: List[Dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not metrics:
        return
    keys = list(metrics[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(metrics)
