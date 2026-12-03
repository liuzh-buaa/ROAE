"""Action masking modules for EC-ROAA.

Each masker maintains a mask_table of shape (num_states, num_actions)
with values in {eta, 1.0}. Only candidate actions (right-like S0-D1)
are ever masked; Up, Down, Left always remain 1.0.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch import Tensor

from ec_roaa.risk_utils import cvar_from_quantiles, empirical_quantile


class BaseMasker(ABC):
    """Abstract base for action maskers.

    Parameters
    ----------
    num_states : int
    num_actions : int
    candidate_actions : list[int]
        Action indices eligible for masking (e.g. [3..18]).
    eta : float
        Soft-mask suppression value (e.g. 0.05).
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        candidate_actions: List[int],
        eta: float,
    ) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.candidate_actions = candidate_actions
        self.eta = eta

        # Mask table: all 1.0 initially (no masking)
        self.mask_table = torch.ones(num_states, num_actions)

        # Diagnostics: per-state reference action and set of masked actions
        self.ref_actions: Dict[int, int] = {}
        self.masked_pairs: Dict[int, List[Tuple[int, int]]] = {}

    def get_mask(self, state: int) -> Tensor:
        """Return mask vector for a single state, shape (num_actions,)."""
        return self.mask_table[state]

    @abstractmethod
    def update(
        self,
        ensemble: "QuantileCriticEnsemble",  # noqa: F821
        visit_counts: Optional[np.ndarray] = None,
        min_visits: int = 0,
    ) -> None:
        """Recompute the mask table from current critic estimates."""

    def _reset_table(self) -> None:
        """Reset mask table to all 1.0 and clear diagnostics."""
        self.mask_table.fill_(1.0)
        self.ref_actions.clear()
        self.masked_pairs.clear()


class NoMasker(BaseMasker):
    """No-op masker: never masks any action."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        candidate_actions: List[int],
        eta: float = 0.05,
    ) -> None:
        super().__init__(num_states, num_actions, candidate_actions, eta)

    def update(
        self,
        ensemble: "QuantileCriticEnsemble",  # noqa: F821
        visit_counts: Optional[np.ndarray] = None,
        min_visits: int = 0,
    ) -> None:
        pass  # mask_table stays all-ones


class MeanMasker(BaseMasker):
    """Mean-equivalence masker.

    Masks candidate action *a* if
    ``|Q_bar(ref) - Q_bar(a)| <= epsilon_q``
    where Q_bar is the ensemble-mean of the mean quantile return.

    Parameters
    ----------
    epsilon_q : float
        Mean-equivalence threshold.
    risk_states : set[int]
        Flat state indices of risk states (mask only computed there).
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        candidate_actions: List[int],
        eta: float,
        epsilon_q: float,
        risk_states: Set[int],
    ) -> None:
        super().__init__(num_states, num_actions, candidate_actions, eta)
        self.epsilon_q = epsilon_q
        self.risk_states = risk_states

    def update(
        self,
        ensemble: "QuantileCriticEnsemble",  # noqa: F821
        visit_counts: Optional[np.ndarray] = None,
        min_visits: int = 0,
    ) -> None:
        self._reset_table()

        for s in self.risk_states:
            q_bar = ensemble.compute_action_means(s)  # (A,)
            cand = self.candidate_actions

            # Visit-count gating: only consider sufficiently visited candidates
            if visit_counts is not None and min_visits > 0:
                visited_cand = [a for a in cand if visit_counts[s, a] >= min_visits]
                if len(visited_cand) < 2:
                    continue  # Not enough data to mask
                cand = visited_cand

            cand_vals = q_bar[cand]  # values for candidate actions

            # Reference = argmax mean among candidates
            best_idx = int(cand_vals.argmax().item())
            ref = cand[best_idx]
            ref_val = cand_vals[best_idx].item()
            self.ref_actions[s] = ref

            pairs: List[Tuple[int, int]] = []
            for a in cand:
                if a == ref:
                    continue
                if abs(ref_val - q_bar[a].item()) <= self.epsilon_q:
                    self.mask_table[s, a] = self.eta
                    pairs.append((ref, a))
            self.masked_pairs[s] = pairs


class ECROAAMasker(BaseMasker):
    """Epistemic-calibrated CVaR-equivalence masker.

    Masks candidate action *a* if the q-th empirical quantile of
    ``|CVaR_m(ref) - CVaR_m(a)|`` across ensemble members is ``<= epsilon_rho``.

    Reference selection uses conservative LCB-CVaR by default:
        score(s,a) = mean_m CVaR_m(s,a) - reference_lcb_beta * std_m CVaR_m(s,a)
        ref = argmax_a score(s,a)

    Parameters
    ----------
    epsilon_rho : float
        CVaR-equivalence threshold.
    alpha : float
        CVaR tail fraction.
    ensemble_quantile_q : float
        Upper quantile of discrepancy distribution (e.g. 1.0).
    risk_states : set[int]
        Flat state indices of risk states.
    reference_selection : str
        'lcb_cvar' (default) or 'mean_cvar'.
    reference_lcb_beta : float
        Coefficient for std penalty in LCB-CVaR reference selection.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        candidate_actions: List[int],
        eta: float,
        epsilon_rho: float,
        alpha: float,
        ensemble_quantile_q: float,
        risk_states: Set[int],
        reference_selection: str = "lcb_cvar",
        reference_lcb_beta: float = 1.0,
    ) -> None:
        super().__init__(num_states, num_actions, candidate_actions, eta)
        self.epsilon_rho = epsilon_rho
        self.alpha = alpha
        self.ensemble_quantile_q = ensemble_quantile_q
        self.risk_states = risk_states
        self.reference_selection = reference_selection
        self.reference_lcb_beta = reference_lcb_beta

    def update(
        self,
        ensemble: "QuantileCriticEnsemble",  # noqa: F821
        visit_counts: Optional[np.ndarray] = None,
        min_visits: int = 0,
    ) -> None:
        self._reset_table()

        for s in self.risk_states:
            # (M, A) per-member CVaR for each action
            cvars = ensemble.compute_action_cvars(s, self.alpha)
            cand = self.candidate_actions

            # Visit-count gating: only consider sufficiently visited candidates
            if visit_counts is not None and min_visits > 0:
                visited_cand = [a for a in cand if visit_counts[s, a] >= min_visits]
                if len(visited_cand) < 2:
                    continue  # Not enough data to mask
                cand = visited_cand

            cand_cvars = cvars[:, cand]  # (M, |C|)

            # Reference selection
            if self.reference_selection == "lcb_cvar":
                # LCB-CVaR: score = mean - beta * std
                mean_cvars = cand_cvars.mean(dim=0)  # (|C|,)
                std_cvars = cand_cvars.std(dim=0) if cvars.shape[0] > 1 else torch.zeros_like(mean_cvars)
                scores = mean_cvars - self.reference_lcb_beta * std_cvars
                best_idx = int(scores.argmax().item())
            else:
                # Fallback: argmax ensemble-mean CVaR
                mean_cvars = cand_cvars.mean(dim=0)  # (|C|,)
                best_idx = int(mean_cvars.argmax().item())

            ref = cand[best_idx]
            self.ref_actions[s] = ref

            ref_cvars = cvars[:, ref]  # (M,)

            pairs: List[Tuple[int, int]] = []
            for i, a in enumerate(cand):
                if a == ref:
                    continue
                # Discrepancy across ensemble members
                d_m = (ref_cvars - cvars[:, a]).abs()  # (M,)
                q_val = empirical_quantile(d_m, self.ensemble_quantile_q)
                if q_val <= self.epsilon_rho:
                    self.mask_table[s, a] = self.eta
                    pairs.append((ref, a))
            self.masked_pairs[s] = pairs
