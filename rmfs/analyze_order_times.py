"""
Analyze order completion times from collected .npz files.

Metrics:
  Obj        — makespan: overall completion time of the scheduling process (per seed)
  CompT      — average order completion time from arrival to fulfillment (per seed)
  TailCompT  — average completion time of the slowest 10% of orders (per seed)
  ViolRate   — fraction of orders exceeding a service-level threshold (per seed)

Results are reported as mean ± std across seeds.

Usage:

  # Auto-discover all .npz files in output/
  python analyze_order_times.py

  # Specify files explicitly
  python analyze_order_times.py --files output/ec_roaa.npz output/daet.npz

  # Custom threshold and tail fraction
  python analyze_order_times.py --threshold 300 --tail-fraction 0.1
"""
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import tyro


@dataclass
class Args:
    files: Optional[List[str]] = None
    """npz files to analyze. If None, auto-discover all .npz in --input-dir."""
    input_dir: str = "output"
    """directory to search for .npz files (used when --files is not set)"""
    threshold: float = 200.0
    """service-level threshold (seconds) for ViolRate"""
    tail_fraction: float = 0.1
    """fraction of slowest orders for TailCompT (default: top 10%)"""


def load_npz(path: str):
    """Load npz and return (durations, makespans_or_None)."""
    data = np.load(path)
    durations = data["durations"].astype(np.float64)
    makespans = data["makespans"].astype(np.float64) if "makespans" in data else None
    return durations, makespans


def compute_metrics(durations, makespans, threshold, tail_fraction):
    """Compute per-seed Obj, CompT, TailCompT, ViolRate.

    Returns:
        obj:        (num_seeds,) makespan per seed (NaN if unavailable)
        comp_t:     (num_seeds,) mean order duration per seed
        tail_comp_t:(num_seeds,) TailCompT per seed
        viol_rate:  (num_seeds,) ViolRate per seed
    """
    num_seeds = durations.shape[0]
    obj = np.full(num_seeds, np.nan)
    comp_t = np.empty(num_seeds)
    tail_comp_t = np.empty(num_seeds)
    viol_rate = np.empty(num_seeds)

    if makespans is not None:
        obj = makespans

    for i in range(num_seeds):
        valid = durations[i][durations[i] >= 0]
        n = len(valid)
        if n == 0:
            comp_t[i] = np.nan
            tail_comp_t[i] = np.nan
            viol_rate[i] = np.nan
            continue

        # CompT: mean order duration
        comp_t[i] = valid.mean()

        # TailCompT: mean of the slowest tail_fraction orders
        k = max(1, int(np.ceil(n * tail_fraction)))
        sorted_desc = np.sort(valid)[::-1]
        tail_comp_t[i] = sorted_desc[:k].mean()

        # ViolRate: fraction exceeding threshold
        viol_rate[i] = (valid > threshold).sum() / n

    return obj, comp_t, tail_comp_t, viol_rate


def _fmt(mean, std):
    """Format mean ± std."""
    return f"{mean:7.2f} ± {std:<7.2f}"


def _fmt4(mean, std):
    """Format mean ± std (4 decimals)."""
    return f"{mean:7.4f} ± {std:<7.4f}"


def main():
    args = tyro.cli(Args)

    # Discover files
    if args.files:
        npz_files = args.files
    else:
        npz_files = sorted(
            os.path.join(args.input_dir, f)
            for f in os.listdir(args.input_dir)
            if f.endswith(".npz")
        )

    if not npz_files:
        print(f"No .npz files found in {args.input_dir}")
        return

    # Header
    print(f"Threshold = {args.threshold:.0f}s | Tail fraction = {args.tail_fraction:.0%}")
    print()
    print(
        f"{'Method':<30s}  {'Obj':>18s}  {'CompT':>18s}"
        f"  {'TailCompT':>18s}  {'ViolRate':>18s}  {'Seeds':>5s}"
    )
    print("-" * 118)

    for path in npz_files:
        name = os.path.splitext(os.path.basename(path))[0]
        durations, makespans = load_npz(path)
        obj, comp_t, tail_comp_t, viol_rate = compute_metrics(
            durations, makespans, args.threshold, args.tail_fraction
        )
        valid = ~np.isnan(tail_comp_t)
        n = valid.sum()

        if np.all(np.isnan(obj)):
            obj_str = f"{'N/A':>18s}"
        else:
            obj_str = _fmt(np.nanmean(obj), np.nanstd(obj))

        print(
            f"{name:<30s}  {obj_str}"
            f"  {_fmt(comp_t[valid].mean(), comp_t[valid].std())}"
            f"  {_fmt(tail_comp_t[valid].mean(), tail_comp_t[valid].std())}"
            f"  {_fmt4(viol_rate[valid].mean(), viol_rate[valid].std())}"
            f"  {n:5d}"
        )

    print()


if __name__ == "__main__":
    main()
