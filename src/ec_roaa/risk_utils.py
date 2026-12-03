"""Risk utility functions for EC-ROAA.

Provides empirical CVaR, quantile helpers, and quantile Huber loss (QR-DQN).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor


def empirical_cvar(returns: np.ndarray | list[float], alpha: float) -> float:
    """Lower-tail CVaR: average of the worst ceil(alpha * N) returns.

    Parameters
    ----------
    returns : array-like
        1-D array of trajectory returns.
    alpha : float
        Tail fraction in (0, 1].

    Returns
    -------
    float
        Empirical CVaR_alpha.
    """
    arr = np.asarray(returns, dtype=np.float64)
    n = len(arr)
    k = max(1, math.ceil(alpha * n))
    if k >= n:
        return float(arr.mean())
    # Partial sort: k smallest elements
    idx = np.argpartition(arr, k)[:k]
    return float(arr[idx].mean())


def empirical_quantile(values: Tensor | np.ndarray, q: float) -> float:
    """Deterministic empirical quantile.

    Parameters
    ----------
    values : Tensor or ndarray
        1-D values.
    q : float
        Quantile level in [0, 1].

    Returns
    -------
    float
        The q-th quantile (linear interpolation).
    """
    if isinstance(values, Tensor):
        values = values.detach().cpu().numpy()
    arr = np.asarray(values, dtype=np.float64).ravel()
    return float(np.quantile(arr, q))


def cvar_from_quantiles(quantiles: Tensor, alpha: float) -> Tensor:
    """Compute lower-tail CVaR from predicted quantiles.

    Sorts along the last dimension, averages the lowest ceil(alpha * N).

    Parameters
    ----------
    quantiles : Tensor
        Shape ``(..., N)`` where N is the number of quantiles.
    alpha : float
        Tail fraction in (0, 1].

    Returns
    -------
    Tensor
        Shape ``(...)`` — CVaR value for each leading index.
    """
    n = quantiles.shape[-1]
    k = max(1, math.ceil(alpha * n))
    sorted_q, _ = quantiles.sort(dim=-1)
    return sorted_q[..., :k].mean(dim=-1)


def quantile_huber_loss(
    pred_quantiles: Tensor,
    target_quantiles: Tensor,
    taus: Tensor,
    kappa: float = 1.0,
) -> Tensor:
    """Quantile regression Huber loss (QR-DQN).

    Parameters
    ----------
    pred_quantiles : Tensor
        Shape ``(B, N)`` — predicted quantile values.
    target_quantiles : Tensor
        Shape ``(B, N)`` — target quantile values (detached).
    taus : Tensor
        Shape ``(N,)`` — quantile midpoints in (0, 1).
    kappa : float
        Huber loss threshold.

    Returns
    -------
    Tensor
        Scalar loss.
    """
    # pred: (B, N, 1), target: (B, 1, N) -> pairwise diff: (B, N, N)
    diff = target_quantiles.unsqueeze(1) - pred_quantiles.unsqueeze(2)  # (B, N_pred, N_target)

    # Huber element-wise
    abs_diff = diff.abs()
    huber = torch.where(
        abs_diff <= kappa,
        0.5 * diff.pow(2),
        kappa * (abs_diff - 0.5 * kappa),
    )

    # Asymmetric weight: taus shape (N,) -> (1, N, 1)
    taus_expanded = taus.unsqueeze(0).unsqueeze(2)  # (1, N_pred, 1)
    indicator = (diff < 0).float()
    weight = torch.abs(taus_expanded - indicator)

    loss = (weight * huber).sum(dim=2).mean(dim=1)  # mean over target quantiles, per-sample
    return loss.mean()  # mean over batch
