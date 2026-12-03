#!/usr/bin/env python
"""Train a single method on the Risk-Alias Corridor GridWorld.

Usage:
    python scripts/train_gridworld.py --method ec_roaa --seed 0
    python scripts/train_gridworld.py --config configs/risk_alias_corridor.yaml --method risk_neutral --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from typing import Any, Dict, List

import torch

from ec_roaa.config_utils import (
    METHODS,
    build_agent,
    build_env,
    load_config,
    parse_device,
    save_metrics_csv,
    set_seed, get_ensemble_size,
)
from ec_roaa.training.trainer import train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main(
    method: str,
    seed: int,
    cfg: Dict[str, Any],
    run_dir: str,
    device: torch.device = torch.device("cpu"),
) -> List[Dict[str, Any]]:
    """Train one method with one seed and return metrics.

    Parameters
    ----------
    method : str
        One of METHODS.
    seed : int
        Random seed.
    cfg : dict
        Parsed YAML config.
    run_dir : str
        Directory for diagnostics output during training.
    device : torch.device
        Training device.

    Returns
    -------
    list[dict]
        Per-update metrics records, each tagged with ``method`` and ``seed``.
    """
    set_seed(seed)

    env = build_env(cfg)
    risk_state_indices = {
        env.state_to_index(tuple(s)) for s in cfg["env"]["risk_states"]
    }
    agent = build_agent(method, env, cfg, risk_state_indices)
    agent.to(device)

    os.makedirs(run_dir, exist_ok=True)

    logger.info("=== method=%s  seed=%d ===", method, seed)

    metrics = train(
        agent, env,
        total_updates=cfg["training"]["total_updates"],
        episodes_per_update=cfg["training"]["episodes_per_update"],
        eval_interval=cfg["training"]["eval_interval"],
        eval_episodes=cfg["training"]["eval_episodes"],
        mask_start_update=cfg["mask"]["mask_start_update"],
        mask_update_interval=cfg["mask"]["update_interval"],
        critic_batch_size=cfg["critic"]["batch_size"],
        critic_updates_per_actor=cfg["critic"]["updates_per_actor_update"],
        critic_target_update_interval=cfg["critic"]["target_update_interval"],
        kappa=cfg["critic"]["kappa"],
        risk_state_indices=risk_state_indices,
        alpha=cfg["training"]["alpha"],
        epsilon_rho=cfg["mask"]["epsilon_rho"],
        diagnostics_dir=run_dir,
        ensemble_quantile_q=cfg["mask"]["ensemble_quantile_q"],
        min_visits_per_state_action=cfg["mask"].get("min_visits_per_state_action", 0),
        seed=seed,
        method=method,
    )

    for m in metrics:
        m["method"] = method
        m["seed"] = seed

    return metrics


def _build_run_dir(method: str, seed: int, cfg: Dict[str, Any], outdir: str) -> str:
    """Build run directory path with hyperparameter info for mask methods."""
    # reference_lcb_beta: LCB-CVaR 参考动作选择的保守度。参考动作 = argmax(CVaR_mean - β·CVaR_std)，β 越大越保守
    # min_visits_per_state_action: 状态-动作对最少访问次数门槛，访问不足时不参与 mask 决策
    # ec_roaa_eta/mean_mask_eta: 软 mask 抑制因子。被 mask 的动作 logit 乘以 η（如 0.1），不是硬删除
    # mask_start_update: mask 启用的 update 轮次，之前只训练不 mask
    # epsilon_rho: CVaR 等价性判定阈值。|CVaR(ref) - CVaR(a)| ≤ ε_ρ 则认为 risk-equivalent，不 mask，固定为 1.0
    # ensemble_quantile_q: 认知不确定性门控分位数。取 ensemble 各成员 CVaR 的第 q 分位（q=1.0 即取 max），用于保守估计，固定为 1.0，只要有一个 ensemble 成员认为 ref 和 a 的 CVaR 差异大，就不 mask。
    # reference_selection: 参考动作选择方式（lcb_cvar / mean 等），固定为 lcb_cvar
    if method == "ec_roaa":
        tag = (
            f"{method}_ensemble_size={get_ensemble_size(cfg, method)},"
            f"quantile_q={cfg['mask']['ensemble_quantile_q']},"
            f"epsilon_rho={cfg['mask']['epsilon_rho']},"
            f"lcb_beta={cfg['mask']['reference_lcb_beta']},"
            f"min_visits={cfg['mask']['min_visits_per_state_action']},"
            f"ec_roaa_eta={cfg['mask']['ec_roaa_eta']},"
            f"total_updates={cfg['training']['total_updates']},"
            f"mask_start_update={cfg['mask']['mask_start_update']}"
        )
    elif method == "mean_mask":
        tag = (
            f"{method}_ensemble_size={get_ensemble_size(cfg, method)},"
            f"epsilon_q={cfg['mask']['epsilon_q']},"
            f"min_visits={cfg['mask']['min_visits_per_state_action']},"
            f"mean_mask_eta={cfg['mask']['mean_mask_eta']},"
            f"total_updates={cfg['training']['total_updates']},"
            f"mask_start_update={cfg['mask']['mask_start_update']}"
        )
    else:
        tag = (
            f"{method}_ensemble_size={get_ensemble_size(cfg, method)},"
            f"total_updates={cfg['training']['total_updates']}"
        )
    return os.path.join(outdir, tag, f"seed_{seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one method on GridWorld")
    parser.add_argument("--config", default="configs/risk_alias_corridor.yaml")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default=None,
                        help="Output dir (default: from config output.results_dir)")
    parser.add_argument("--device", default="cpu",
                        help="Device: cpu, cuda:0, cuda:1, etc.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = parse_device(args.device)
    outdir = args.outdir or cfg.get("output", {}).get("results_dir", "results")

    run_dir = _build_run_dir(args.method, args.seed, cfg, outdir)
    os.makedirs(run_dir, exist_ok=True)

    # Save config
    config_path = os.path.join(run_dir, "config.yaml")
    shutil.copyfile(args.config, config_path)
    logger.info("Saved config to %s", config_path)

    metrics = main(args.method, args.seed, cfg, run_dir, device)

    # Save per-update metrics CSV
    csv_path = os.path.join(run_dir, "metrics.csv")
    save_metrics_csv(metrics, csv_path)
    logger.info("Saved metrics to %s", csv_path)

    # Save final summary JSON
    if metrics:
        final = metrics[-1].copy()
        json_path = os.path.join(run_dir, "final_summary.json")
        with open(json_path, "w") as f:
            json.dump(final, f, indent=2)
        logger.info("Saved final summary to %s", json_path)
