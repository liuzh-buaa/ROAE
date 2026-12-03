#!/usr/bin/env python
"""Aggregate per-run metrics.csv files into a single summary.csv.

Use this after running train_gridworld.py multiple times with different
methods and seeds.  It discovers all results/<method>/seed_<seed>/metrics.csv
files, concatenates them, writes summary.csv, and prints a final summary
table identical to the one produced by sweep_gridworld.py.

Usage:
    python scripts/aggregate_results.py
    python scripts/aggregate_results.py --results results_fix
    python scripts/aggregate_results.py --results results --methods ec_roaa cvar_nomask
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def discover_metrics(results_dir: str, methods=None, seeds=None):
    """Find all metrics.csv files under results_dir."""
    found = []
    if not os.path.isdir(results_dir):
        return found

    for method in sorted(os.listdir(results_dir)):
        method_dir = os.path.join(results_dir, method)
        if not os.path.isdir(method_dir):
            continue
        if methods and method not in methods:
            continue
        for seed_dir_name in sorted(os.listdir(method_dir)):
            if not seed_dir_name.startswith("seed_"):
                continue
            seed = int(seed_dir_name.split("_", 1)[1])
            if seeds is not None and seed not in seeds:
                continue
            csv_path = os.path.join(method_dir, seed_dir_name, "metrics.csv")
            if os.path.exists(csv_path):
                found.append((method, seed, csv_path))
    return found


def main(results: str = "results", methods=None, seeds=None, quiet: bool = False):
    """Aggregate metrics and return (table_last, table_best).

    Args:
        quiet: If True, skip file writes and prints (for programmatic use).

    Returns:
        (table_last, table_best) — aggregated DataFrames with MultiIndex
        columns ``(metric, stat)``.  Returns ``(None, None)`` when no
        recognised metric columns are found.
    """
    entries = discover_metrics(results, methods, seeds)

    if not entries:
        if quiet:
            return None, None
        logger.error("No metrics.csv files found under %s", results)
        sys.exit(1)

    if not quiet:
        logger.info("Found %d metrics files:", len(entries))
        for method, seed, path in entries:
            logger.info("  %s seed=%d  %s", method, seed, path)

    # Concatenate
    frames = []
    for method, seed, path in entries:
        df = pd.read_csv(path)
        # Ensure method/seed columns are present and correct
        df["method"] = method
        df["seed"] = seed
        frames.append(df)

    summary = pd.concat(frames, ignore_index=True)

    if not quiet:
        # Write summary.csv
        summary_path = os.path.join(results, "summary.csv")
        summary.to_csv(summary_path, index=False)
        logger.info("Saved %s (%d records)", summary_path, len(summary))

    # Print final summary table (same format as sweep_gridworld.py)
    last = summary.loc[summary.groupby(["method", "seed"])["update"].idxmax()]

    # Build best-historical version: for each method/seed, if any earlier
    # update had BOTH higher mean_return and higher cvar_0.1_return than the
    # final update, use that row instead (pick highest cvar_0.1_return).
    best = last
    if "mean_return" in summary.columns and "cvar_0.1_return" in summary.columns:
        replaced = []
        new_rows = []
        for (method, seed), final_row in last.groupby(["method", "seed"]):
            final_mr = final_row["mean_return"].values[0]
            final_cv = final_row["cvar_0.1_return"].values[0]
            group = summary[
                (summary["method"] == method) & (summary["seed"] == seed)
            ]
            better = group[
                (group["mean_return"] > final_mr)
                & (group["cvar_0.1_return"] > final_cv)
            ]
            if not better.empty:
                best_idx = better["cvar_0.1_return"].idxmax()
                best_row = summary.loc[[best_idx]]
                new_rows.append(best_row)
                replaced.append(
                    f"  {method} seed={seed}: update {int(final_row['update'].values[0])}"
                    f" -> {int(best_row['update'].values[0])} "
                    f"(mean_return {final_mr:.4f}->{best_row['mean_return'].values[0]:.4f}, "
                    f"cvar {final_cv:.4f}->{best_row['cvar_0.1_return'].values[0]:.4f})"
                )
            else:
                new_rows.append(final_row)
        best = pd.concat(new_rows, ignore_index=False)
        if replaced and not quiet:
            logger.info(
                "Replaced %d method/seed(s) with better historical results:",
                len(replaced),
            )
            for msg in replaced:
                logger.info(msg)

    # Fill NaN in mask metrics with 0 (e.g. risk_neutral/cvar_nomask have no masker)
    fill_cols = ["mask_precision", "risk_equivalent_recall", "unsafe_mask_rate"]
    for col in fill_cols:
        if col in last.columns:
            last[col] = last[col].fillna(0.0)
        if col in best.columns:
            best[col] = best[col].fillna(0.0)

    # Compute F1 from precision and recall (per seed)
    if "mask_precision" in last.columns and "risk_equivalent_recall" in last.columns:
        p = last["mask_precision"]
        r = last["risk_equivalent_recall"]
        last["mask_f1"] = (2 * p * r / (p + r)).fillna(0.0)
    if "mask_precision" in best.columns and "risk_equivalent_recall" in best.columns:
        p = best["mask_precision"]
        r = best["risk_equivalent_recall"]
        best["mask_f1"] = (2 * p * r / (p + r)).fillna(0.0)

    # Determine which metric columns are available
    metric_cols = {
        "mean_return": [("mean_return", "mean"), ("mean_return", "std")],
        "cvar_0.1_return": [("cvar_0.1_return", "mean"), ("cvar_0.1_return", "std")],
        "catastrophe_rate": [("catastrophe_rate", "mean"), ("catastrophe_rate", "std")],
        "unsafe_mask_rate": [("unsafe_mask_rate", "mean"), ("unsafe_mask_rate", "std")],
        "mask_precision": [("mask_precision", "mean"), ("mask_precision", "std")],
        "risk_equivalent_recall": [("risk_equivalent_recall", "mean"), ("risk_equivalent_recall", "std")],
        "soft_action_space_ratio": [("soft_action_space_ratio", "mean"), ("soft_action_space_ratio", "std")],
        "mask_f1": [("mask_f1", "mean"), ("mask_f1", "std")],
    }

    agg_dict = {}
    for col in metric_cols:
        if col in last.columns:
            agg_dict[col] = ["mean", "std"]

    table_last = None
    table_best = None

    # --- Final-update metrics (last) ---
    if agg_dict:
        table_last = last.groupby("method").agg(agg_dict)
        if not quiet:
            print("\n=== Final Metrics (mean +/- std across seeds) ===")
            print(table_last.to_string())
            metrics_path = os.path.join(results, "final_metrics.csv")
            table_last.to_csv(metrics_path)
            logger.info("Saved final-update metrics to %s", metrics_path)
    elif not quiet:
        logger.warning("No recognized metric columns found")

    # --- Best-historical metrics (best) ---
    agg_dict_best = {}
    for col in metric_cols:
        if col in best.columns:
            agg_dict_best[col] = ["mean", "std"]

    if agg_dict_best:
        table_best = best.groupby("method").agg(agg_dict_best)
        if not quiet:
            print("\n=== Best-Historical Metrics (mean +/- std across seeds) ===")
            print(table_best.to_string())
            best_metrics_path = os.path.join(results, "final_best_metrics.csv")
            table_best.to_csv(best_metrics_path)
            logger.info("Saved best-historical metrics to %s", best_metrics_path)

    if not quiet:
        # Also print per-seed final metrics
        display_cols = ["method", "seed", "update"]
        for col in ["mean_return", "cvar_0.1_return", "catastrophe_rate",
                    "actor_loss", "unsafe_mask_rate", "mask_precision",
                    "risk_equivalent_recall", "mask_f1", "soft_action_space_ratio"]:
            if col in last.columns:
                display_cols.append(col)

        per_seed_df = last[display_cols]
        per_seed_metrics_path = os.path.join(results, "per_seed_metrics.csv")
        per_seed_df.to_csv(per_seed_metrics_path, index=False)
        logger.info("Saved per-seed metrics to %s", per_seed_metrics_path)

    return table_last, table_best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate per-run metrics into summary.csv"
    )
    parser.add_argument("--results", default="results_v1",
                        help="Directory containing per-method/seed results")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Methods to include (default: all found)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Seeds to include (default: all found)")
    args = parser.parse_args()
    main(results=args.results, methods=args.methods, seeds=args.seeds)
