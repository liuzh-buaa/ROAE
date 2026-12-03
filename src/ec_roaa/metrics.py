"""Evaluation metrics per docs/experiment_spec.md."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import torch
from torch import Tensor

from ec_roaa.agents.masks import BaseMasker
from ec_roaa.envs.risk_alias_corridor import (
    ACTION_NAMES,
    CATASTROPHE_THRESHOLD,
    NUM_ACTIONS,
    RIGHT_LIKE_ACTIONS,
    SAFE_CLASS,
    RiskAliasCorridorEnv,
    S0, S9, T0, T3, D0, D1,
)
from ec_roaa.risk_utils import empirical_cvar, empirical_quantile, cvar_from_quantiles
from ec_roaa.training.rollout import Trajectory

# Oracle CVaR-equivalent safe group (re-export for backward compat)
SAFE_GROUP = SAFE_CLASS


def compute_performance_metrics(
    trajectories: List[Trajectory],
    alpha: float = 0.1,
) -> Dict[str, float]:
    """Compute risk-sensitive performance metrics from evaluation trajectories.

    Returns
    -------
    dict with keys: mean_return, cvar_0.1_return, catastrophe_rate
    """
    returns = [t.total_return for t in trajectories]
    n = len(trajectories)

    catastrophes = sum(1 for t in trajectories if t.has_dangerous_tail_event)

    return {
        "mean_return": sum(returns) / n if n > 0 else 0.0,
        "cvar_0.1_return": empirical_cvar(returns, alpha) if n > 0 else 0.0,
        "catastrophe_rate": catastrophes / n if n > 0 else 0.0,
    }


def compute_mask_metrics(
    masker: BaseMasker,
    risk_state_indices: Set[int],
    epsilon_rho: float = 1.0,
) -> Dict[str, float]:
    """Compute mask correctness metrics at risk states.

    A masked pair (ref, a) at the risk gate is oracle-valid iff:
        ref in SAFE_GROUP and a in SAFE_GROUP and a != ref

    Parameters
    ----------
    masker : BaseMasker
        The masker with current mask_table and masked_pairs.
    risk_state_indices : set[int]
        Flat state indices of risk states.
    epsilon_rho : float
        Threshold for oracle CVaR-equivalence validation.

    Returns
    -------
    dict with keys: unsafe_mask_rate, mask_precision,
        risk_equivalent_recall, soft_action_space_ratio,
        safe_reference_rate, unsafe_reference_rate,
        num_masked_pairs, num_valid_masked_pairs, num_unsafe_masked_pairs,
        and reference frequencies for all right-like actions.
    """
    total_pairs = 0
    valid_pairs = 0
    unsafe_pairs = 0

    safe_ref_count = 0
    unsafe_ref_count = 0
    total_ref_count = 0

    # Reference frequency counters
    ref_freq = {a: 0 for a in RIGHT_LIKE_ACTIONS}

    for s in risk_state_indices:
        ref = masker.ref_actions.get(s)
        if ref is not None:
            total_ref_count += 1
            if ref in SAFE_GROUP:
                safe_ref_count += 1
            else:
                unsafe_ref_count += 1
            if ref in ref_freq:
                ref_freq[ref] += 1

        pairs = masker.masked_pairs.get(s, [])
        for ref_a, a in pairs:
            total_pairs += 1
            # Valid iff both ref and action are in the safe class
            if ref_a in SAFE_GROUP and a in SAFE_GROUP and a != ref_a:
                valid_pairs += 1
            else:
                unsafe_pairs += 1

    # --- unsafe_mask_rate ---
    unsafe_mask_rate = unsafe_pairs / total_pairs if total_pairs > 0 else 0.0

    # --- mask_precision ---
    mask_precision = valid_pairs / total_pairs if total_pairs > 0 else float("nan")

    # --- risk_equivalent_recall ---
    # At each risk state, if ref is in SAFE_GROUP, the desired safe aliases
    # to mask are SAFE_GROUP - {ref}. Count how many are actually masked.
    total_oracle_aliases = 0
    masked_oracle_aliases = 0

    for s in risk_state_indices:
        ref = masker.ref_actions.get(s)
        if ref is None:
            continue

        if ref in SAFE_GROUP:
            # Other safe-group members should be masked
            for a in SAFE_GROUP:
                if a == ref:
                    continue
                total_oracle_aliases += 1
                if masker.mask_table[s, a].item() < 1.0:
                    masked_oracle_aliases += 1
        else:
            # Wrong reference — all safe aliases are missed
            total_oracle_aliases += len(SAFE_GROUP) - 1

    risk_equivalent_recall = (
        masked_oracle_aliases / total_oracle_aliases
        if total_oracle_aliases > 0
        else 0.0
    )

    # --- safe_reference_rate ---
    safe_reference_rate = (
        safe_ref_count / total_ref_count if total_ref_count > 0 else 0.0
    )

    # --- unsafe_reference_rate ---
    unsafe_reference_rate = (
        unsafe_ref_count / total_ref_count if total_ref_count > 0 else 0.0
    )

    # --- soft_action_space_ratio ---
    asr_sum = 0.0
    for s in risk_state_indices:
        asr_sum += masker.mask_table[s].sum().item() / NUM_ACTIONS
    soft_action_space_ratio = (
        asr_sum / len(risk_state_indices) if risk_state_indices else 1.0
    )

    result = {
        "unsafe_mask_rate": unsafe_mask_rate,
        "mask_precision": mask_precision,
        "risk_equivalent_recall": risk_equivalent_recall,
        "safe_reference_rate": safe_reference_rate,
        "unsafe_reference_rate": unsafe_reference_rate,
        "soft_action_space_ratio": soft_action_space_ratio,
        "num_masked_pairs": total_pairs,
        "num_valid_masked_pairs": valid_pairs,
        "num_unsafe_masked_pairs": unsafe_pairs,
    }

    # Reference frequencies
    for a in RIGHT_LIKE_ACTIONS:
        result[f"ref_freq_{ACTION_NAMES[a]}"] = ref_freq[a]

    return result


def compute_all_metrics(
    trajectories: List[Trajectory],
    masker: BaseMasker,
    risk_state_indices: Set[int],
    alpha: float = 0.1,
    epsilon_rho: float = 1.0,
) -> Dict[str, float]:
    """Combine performance and mask metrics."""
    m = compute_performance_metrics(trajectories, alpha)
    m.update(compute_mask_metrics(masker, risk_state_indices, epsilon_rho))
    return m


def compute_mask_diagnostics(
    masker: BaseMasker,
    ensemble: "QuantileCriticEnsemble",  # noqa: F821
    actor: "TabularSoftmaxActor",  # noqa: F821
    risk_state_indices: Set[int],
    replay: "ReplayBuffer",  # noqa: F821
    env: RiskAliasCorridorEnv = None,
    alpha: float = 0.1,
    ensemble_quantile_q: float = 1.0,
) -> List[Dict[str, float]]:
    """Per-state per-candidate-action diagnostics at risk states.

    Returns a list of dicts, one per (risk_state, candidate_action) pair.
    """
    import torch

    candidate_actions = RIGHT_LIKE_ACTIONS
    rows: List[Dict[str, float]] = []

    for s in sorted(risk_state_indices):
        ref = masker.ref_actions.get(s)

        # State coordinates
        if env is not None:
            sx, sy = env.index_to_state(s)
        else:
            sx, sy = s % 10, s // 10

        # Ensemble CVaR per member: (M, A)
        cvars = ensemble.compute_action_cvars(s, alpha)
        # Ensemble mean Q: (A,)
        means = ensemble.compute_action_means(s)

        # Raw (unmasked) policy probs
        raw_logits = actor.logits[s].detach()
        raw_probs = torch.softmax(raw_logits, dim=0)
        # Masked policy probs
        mask = masker.mask_table[s]
        masked_logits = raw_logits + torch.log(mask.to(raw_logits.device))
        masked_probs = torch.softmax(masked_logits, dim=0)

        # Visit counts from replay buffer
        visit_counts = _compute_visit_counts(replay, s, NUM_ACTIONS)
        # Tail event counts from replay
        tail_counts = _compute_tail_event_counts(replay, s, NUM_ACTIONS)

        for a in candidate_actions:
            oracle_mean = RiskAliasCorridorEnv.oracle_extra_mean(a)
            oracle_cvar = RiskAliasCorridorEnv.oracle_extra_cvar(a, alpha)

            cvar_per_member = cvars[:, a]  # (M,)
            est_cvar_avg = cvar_per_member.mean().item()
            est_cvar_std = cvar_per_member.std().item() if cvars.shape[0] > 1 else 0.0
            est_mean_avg = means[a].item()

            # Epistemic discrepancy relative to ref
            if ref is not None:
                ref_cvars = cvars[:, ref]
                d_m = (ref_cvars - cvar_per_member).abs()
                disc_q = empirical_quantile(d_m, ensemble_quantile_q)
            else:
                disc_q = float("nan")

            is_masked = masker.mask_table[s, a].item() < 1.0
            mask_val = masker.mask_table[s, a].item()

            # Oracle equivalence to reference
            if ref is not None:
                is_oracle_equiv = (ref in SAFE_GROUP and a in SAFE_GROUP)
            else:
                is_oracle_equiv = False

            rows.append({
                "state_x": sx,
                "state_y": sy,
                "reference_action": ref if ref is not None else -1,
                "reference_action_name": ACTION_NAMES[ref] if ref is not None else "none",
                "action": a,
                "action_name": ACTION_NAMES[a],
                "oracle_mean": oracle_mean,
                "oracle_cvar_0.1": oracle_cvar,
                "estimated_mean_ensemble_avg": est_mean_avg,
                "estimated_cvar_ensemble_avg": est_cvar_avg,
                "estimated_cvar_ensemble_std": est_cvar_std,
                "epistemic_discrepancy_quantile": disc_q,
                "is_masked": int(is_masked),
                "mask_value": mask_val,
                "is_oracle_equivalent_to_reference": int(is_oracle_equiv),
                "visit_count_state_action": visit_counts[a],
                "tail_event_count_state_action": tail_counts[a],
                "raw_policy_prob": raw_probs[a].item(),
                "masked_policy_prob": masked_probs[a].item(),
            })

    return rows


def _compute_visit_counts(replay: "ReplayBuffer", state: int, num_actions: int) -> List[int]:  # noqa: F821
    """Count visits per action at a given state in the replay buffer."""
    import numpy as np
    counts = [0] * num_actions
    if len(replay) == 0:
        return counts
    mask = replay.states[:len(replay)] == state
    if not mask.any():
        return counts
    actions = replay.actions[:len(replay)][mask]
    for a in actions:
        counts[int(a)] += 1
    return counts


def _compute_tail_event_counts(replay: "ReplayBuffer", state: int, num_actions: int) -> List[int]:  # noqa: F821
    """Count tail-like events (large negative extra rewards) per action at state."""
    import numpy as np
    counts = [0] * num_actions
    if len(replay) == 0:
        return counts
    mask = replay.states[:len(replay)] == state
    if not mask.any():
        return counts
    actions = replay.actions[:len(replay)][mask]
    rewards = replay.rewards[:len(replay)][mask]
    # A tail event: reward < base_step_reward + catastrophe_threshold + goal_bonus
    # At the risk gate terminal transition: reward = -1 + extra + 30
    # Catastrophic extra <= -15 means reward <= -1 + (-15) + 30 = 14
    # Use a simpler heuristic: reward < 14 at the risk gate
    for a_val, r_val in zip(actions, rewards):
        if r_val <= 14.0:
            counts[int(a_val)] += 1
    return counts
