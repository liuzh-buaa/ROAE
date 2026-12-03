#!/usr/bin/env python
"""Generate plots from sweep results.

Usage:
    python scripts/plot_gridworld.py
    python scripts/plot_gridworld.py --results results --figures figures
"""

from __future__ import annotations

import argparse
import logging
import os

from ec_roaa.config_utils import load_config
from ec_roaa.plotting import generate_all_plots

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate GridWorld plots")
    parser.add_argument("--config", default="configs/risk_alias_corridor.yaml")
    parser.add_argument("--results", default=None,
                        help="Directory containing summary.csv (default: from config output.results_dir)")
    parser.add_argument("--figures", default=None,
                        help="Output dir (default: from config output.figures_dir)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results_dir = args.results or cfg.get("output", {}).get("results_dir", "results")
    figures_dir = args.figures or cfg.get("output", {}).get("figures_dir", "figures")

    csv_path = os.path.join(results_dir, "summary.csv")
    if not os.path.exists(csv_path):
        logger.error("summary.csv not found at %s. Run sweep_gridworld.py first.", csv_path)
        return

    logger.info("Reading %s", csv_path)
    generate_all_plots(results_dir, figures_dir)
    logger.info("Plots saved to %s/", figures_dir)

    for name in ["mean_return_curve.pdf", "cvar_return_curve.pdf",
                  "mask_correctness_curve.pdf", "final_bar_metrics.pdf"]:
        path = os.path.join(figures_dir, name)
        if os.path.exists(path):
            logger.info("  %s", path)


if __name__ == "__main__":
    main()
