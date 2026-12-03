"""Plotting utilities for EC-ROAA GridWorld experiments."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Consistent styling per method
METHOD_STYLES: Dict[str, Dict] = {
    "risk_neutral": {"color": "#1f77b4", "label": "Risk-Neutral"},
    "cvar_nomask": {"color": "#ff7f0e", "label": "CVaR-NoMask"},
    "mean_mask": {"color": "#d62728", "label": "Mean-Mask"},
    "ec_roaa": {"color": "#2ca02c", "label": "EC-ROAA"},
}


def _style(method: str) -> Dict:
    return METHOD_STYLES.get(method, {"color": "gray", "label": method})


def _aggregate(df: pd.DataFrame, metric: str, x: str = "update"):
    """Group by (method, x), compute mean and std across seeds."""
    grouped = df.groupby(["method", x])[metric]
    return grouped.mean(), grouped.std()


def plot_learning_curve(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    outpath: str,
    x: str = "update",
) -> None:
    """Plot a metric vs training update for all methods, with seed shading."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for method in df["method"].unique():
        s = _style(method)
        mdf = df[df["method"] == method]
        mean, std = _aggregate(mdf, metric, x)

        xs = mean.index.get_level_values(x)
        ys = mean.values
        errs = std.values if std is not None else np.zeros_like(ys)

        ax.plot(xs, ys, color=s["color"], label=s["label"], linewidth=2)
        ax.fill_between(xs, ys - errs, ys + errs, color=s["color"], alpha=0.15)

    ax.set_xlabel("Update")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_final_bar(
    df: pd.DataFrame,
    metrics: List[str],
    ylabels: List[str],
    title: str,
    outpath: str,
) -> None:
    """Bar chart of final-update metrics across methods."""
    # Take last update per method/seed
    last = df.loc[df.groupby(["method", "seed"])["update"].idxmax()]

    methods = [m for m in METHOD_STYLES if m in last["method"].unique()]
    n_metrics = len(metrics)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric, ylabel in zip(axes, metrics, ylabels):
        means = []
        stds = []
        colors = []
        labels = []
        for method in methods:
            mdf = last[last["method"] == method]
            means.append(mdf[metric].mean())
            stds.append(mdf[metric].std())
            s = _style(method)
            colors.append(s["color"])
            labels.append(s["label"])

        x = np.arange(len(methods))
        ax.bar(x, means, yerr=stds, color=colors, capsize=4, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(results_dir: str, figures_dir: str) -> None:
    """Read aggregated results and produce all standard plots.

    Expects ``results_dir/summary.csv`` with columns including:
    method, seed, update, mean_return, cvar_0.1_return,
    catastrophe_rate, unsafe_mask_rate, mask_precision,
    risk_equivalent_recall, soft_action_space_ratio.
    """
    csv_path = os.path.join(results_dir, "summary.csv")
    df = pd.read_csv(csv_path)
    os.makedirs(figures_dir, exist_ok=True)

    # 1. Mean return curve
    plot_learning_curve(
        df, "mean_return", "Mean Return", "Mean Return vs Update",
        os.path.join(figures_dir, "mean_return_curve.pdf"),
    )

    # 2. CVaR return curve
    plot_learning_curve(
        df, "cvar_0.1_return", "CVaR₀.₁ Return", "CVaR₀.₁ Return vs Update",
        os.path.join(figures_dir, "cvar_return_curve.pdf"),
    )

    # 3. Mask correctness curve (unsafe_mask_rate and risk_equivalent_recall)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for method in df["method"].unique():
        s = _style(method)
        mdf = df[df["method"] == method]

        for ax, metric, ylabel in [
            (ax1, "unsafe_mask_rate", "Unsafe Mask Rate"),
            (ax2, "risk_equivalent_recall", "Risk-Equivalent Recall"),
        ]:
            mean, std = _aggregate(mdf, metric)
            xs = mean.index.get_level_values("update")
            ys = mean.values
            errs = std.values
            ax.plot(xs, ys, color=s["color"], label=s["label"], linewidth=2)
            ax.fill_between(xs, ys - errs, ys + errs, color=s["color"], alpha=0.15)

    for ax, ylabel in [(ax1, "Unsafe Mask Rate"), (ax2, "Risk-Equivalent Recall")]:
        ax.set_xlabel("Update")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Mask Correctness", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "mask_correctness_curve.pdf"), bbox_inches="tight")
    plt.close(fig)

    # 4. Final bar metrics
    plot_final_bar(
        df,
        metrics=["mean_return", "cvar_0.1_return", "catastrophe_rate", "soft_action_space_ratio"],
        ylabels=["Mean Return", "CVaR₀.₁ Return", "Catastrophe Rate", "Action Space Ratio"],
        title="Final Metrics Comparison",
        outpath=os.path.join(figures_dir, "final_bar_metrics.pdf"),
    )
