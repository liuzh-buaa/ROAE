"""Risk-Alias Forced-Gate GridWorld environment.

A 10x5 grid with 19 actions (Up, Down, Left, S0-S9, T0-T3, D0-D1) designed
to test risk-oriented action abstraction under trajectory-level CVaR
optimization.

The filename remains risk_alias_corridor.py for backward compatibility, but
the actual environment is risk_alias_forced_gate.

See CLAUDE.md and docs/experiment_spec.md for the full specification.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Action indices
# ---------------------------------------------------------------------------
UP = 0
DOWN = 1
LEFT = 2
# Safe CVaR-equivalent aliases (CVaR_0.1 = -4, mean = -0.4)
S0 = 3
S1 = 4
S2 = 5
S3 = 6
S4 = 7
S5 = 8
S6 = 9
S7 = 10
S8 = 11
S9 = 12
# Mean-good catastrophic traps (mean = -0.25, CVaR much worse)
T0 = 13
T1 = 14
T2 = 15
T3 = 16
# Dominated distractors
D0 = 17
D1 = 18

ACTION_NAMES = [
    "Up", "Down", "Left",
    "S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9",
    "T0", "T1", "T2", "T3",
    "D0", "D1",
]

NUM_ACTIONS = len(ACTION_NAMES)  # 19

# Right-like action indices (candidates for masking)
RIGHT_LIKE_ACTIONS = list(range(S0, D1 + 1))  # [3..18]

# Oracle CVaR-equivalent safe class at the risk gate
SAFE_CLASS = set(range(S0, S9 + 1))  # {3,4,5,6,7,8,9,10,11,12}

# Catastrophe threshold for risk-gate extra reward
CATASTROPHE_THRESHOLD = -15.0

# ---------------------------------------------------------------------------
# Extra-reward distributions at the risk gate for each right-like action.
# Each entry is a list of (reward, probability) pairs.
# ---------------------------------------------------------------------------
EXTRA_REWARD_DISTS: dict[int, list[tuple[float, float]]] = {
    # Safe CVaR-equivalent aliases: all have mean=-0.4, CVaR_0.1=-4
    S0: [(-4.0, 0.1), (0.0, 0.9)],
    S1: [(-4.0, 0.1), (0.0, 0.9)],
    S2: [(-4.0, 0.1), (2.0, 0.45), (-2.0, 0.45)],
    S3: [(-4.0, 0.1), (3.0, 0.30), (-1.5, 0.60)],
    S4: [(-4.0, 0.1), (1.0, 0.60), (-2.0, 0.30)],
    S5: [(-4.0, 0.1), (4.0, 0.18), (-1.0, 0.72)],
    S6: [(-4.0, 0.1), (0.5, 0.45), (-0.5, 0.45)],
    S7: [(-4.0, 0.1), (2.0, 0.30), (-1.0, 0.60)],
    S8: [(-4.0, 0.1), (3.5, 0.20), (-1.0, 0.70)],
    S9: [(-4.0, 0.1), (0.5, 0.60), (-1.0, 0.30)],
    # Mean-good catastrophic traps: mean=-0.25, much worse CVaR
    T0: [(-40.0, 0.1), (4.1666667, 0.9)],
    T1: [(-30.0, 0.1), (3.0555556, 0.9)],
    T2: [(-20.0, 0.1), (1.9444444, 0.9)],
    T3: [(-15.0, 0.1), (1.3888889, 0.9)],
    # Dominated distractors
    D0: [(-12.0, 1.0)],
    D1: [(-25.0, 1.0)],
}


def _oracle_mean(dist: list[tuple[float, float]]) -> float:
    return sum(r * p for r, p in dist)


def _oracle_cvar(dist: list[tuple[float, float]], alpha: float) -> float:
    """Compute exact lower-tail CVaR_alpha for a discrete distribution.

    Sorts outcomes ascending, accumulates probability mass up to alpha,
    and computes the conditional expectation of that lower tail.
    """
    sorted_dist = sorted(dist, key=lambda x: x[0])
    remaining_alpha = alpha
    weighted_sum = 0.0
    for reward, prob in sorted_dist:
        take = min(prob, remaining_alpha)
        weighted_sum += reward * take
        remaining_alpha -= take
        if remaining_alpha <= 1e-12:
            break
    return weighted_sum / alpha


# Default blocked cells: wall at x=8 except (8,2)
DEFAULT_BLOCKED_CELLS = [(8, 0), (8, 1), (8, 3), (8, 4)]


class RiskAliasCorridorEnv:
    """Risk-Alias Forced-Gate GridWorld.

    The filename and class name remain for backward compatibility, but the
    actual environment is risk_alias_forced_gate as specified in CLAUDE.md.

    Parameters
    ----------
    grid_width : int
        Number of columns (default 10).
    grid_height : int
        Number of rows (default 5).
    start : tuple[int, int]
        (col, row) start position.
    goal : tuple[int, int]
        (col, row) goal position.
    risk_states : list[tuple[int, int]]
        Positions where right-like actions have stochastic extra rewards.
        In the forced-gate design this should be [(8, 2)].
    blocked_cells : list[tuple[int, int]] or None
        Cells that block movement. Default: wall at x=8 except (8,2).
    max_steps : int
        Maximum episode length before truncation.
    base_step_reward : float
        Reward for every step.
    goal_bonus : float
        Additional reward when reaching the goal.
    """

    def __init__(
        self,
        grid_width: int = 10,
        grid_height: int = 5,
        start: tuple[int, int] = (0, 2),
        goal: tuple[int, int] = (9, 2),
        risk_states: list[tuple[int, int]] | None = None,
        blocked_cells: list[tuple[int, int]] | None = None,
        max_steps: int = 30,
        base_step_reward: float = -1.0,
        goal_bonus: float = 30.0,
    ) -> None:
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.risk_states: set[tuple[int, int]] = set(
            tuple(s) for s in (risk_states or [(8, 2)])
        )
        self.blocked_cells: set[tuple[int, int]] = set(
            tuple(c) for c in (blocked_cells if blocked_cells is not None
                                else DEFAULT_BLOCKED_CELLS)
        )
        self.max_steps = max_steps
        self.base_step_reward = base_step_reward
        self.goal_bonus = goal_bonus

        self.num_states = grid_width * grid_height
        self.num_actions = NUM_ACTIONS

        # Internal state
        self._pos: tuple[int, int] = self.start
        self._step_count: int = 0
        self._rng: np.random.Generator = np.random.default_rng(seed=0)

    # ------------------------------------------------------------------
    # Index conversions
    # ------------------------------------------------------------------
    def state_to_index(self, pos: tuple[int, int]) -> int:
        """Convert (col, row) to a flat state index (row-major)."""
        col, row = pos
        return row * self.grid_width + col

    def index_to_state(self, idx: int) -> tuple[int, int]:
        """Convert flat state index to (col, row)."""
        row = idx // self.grid_width
        col = idx % self.grid_width
        return (col, row)

    # ------------------------------------------------------------------
    # Oracle helpers
    # ------------------------------------------------------------------
    def is_risk_state(self, pos: tuple[int, int]) -> bool:
        return tuple(pos) in self.risk_states

    def is_blocked(self, pos: tuple[int, int]) -> bool:
        return tuple(pos) in self.blocked_cells

    @staticmethod
    def oracle_extra_mean(action: int) -> float:
        """Return the exact expected extra reward for a right-like action at a risk state."""
        dist = EXTRA_REWARD_DISTS.get(action)
        if dist is None:
            return 0.0
        return _oracle_mean(dist)

    @staticmethod
    def oracle_extra_cvar(action: int, alpha: float = 0.1) -> float:
        """Return the exact CVaR_alpha of extra reward for a right-like action at a risk state."""
        dist = EXTRA_REWARD_DISTS.get(action)
        if dist is None:
            return 0.0
        return _oracle_cvar(dist, alpha)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        """Reset the environment. Returns (state_index, info)."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._pos = self.start
        self._step_count = 0
        info = {"position": self._pos}
        return self.state_to_index(self._pos), info

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Take an action.

        Returns
        -------
        next_state_index : int
        reward : float
        done : bool
            True if goal reached.
        truncated : bool
            True if max_steps exceeded.
        info : dict
        """
        assert 0 <= action < NUM_ACTIONS, f"Invalid action {action}"

        col, row = self._pos
        extra_reward = 0.0
        catastrophic_event = False

        # --- Movement ---
        if action == UP:
            new_row = max(row - 1, 0)
            new_pos = (col, new_row)
            if self.is_blocked(new_pos):
                new_pos = (col, row)  # stay in place
            col, row = new_pos
        elif action == DOWN:
            new_row = min(row + 1, self.grid_height - 1)
            new_pos = (col, new_row)
            if self.is_blocked(new_pos):
                new_pos = (col, row)
            col, row = new_pos
        elif action == LEFT:
            new_col = max(col - 1, 0)
            new_pos = (new_col, row)
            if self.is_blocked(new_pos):
                new_pos = (col, row)
            col, row = new_pos
        elif action in RIGHT_LIKE_ACTIONS:
            # Sample extra reward at risk states before moving
            if self.is_risk_state(self._pos):
                extra_reward, catastrophic_event = self._sample_extra(action)
            new_col = min(col + 1, self.grid_width - 1)
            new_pos = (new_col, row)
            if self.is_blocked(new_pos):
                new_pos = (col, row)
            col, row = new_pos
        else:
            raise ValueError(f"Unknown action {action}")

        self._pos = (col, row)
        self._step_count += 1

        # --- Reward ---
        done = self._pos == self.goal
        reward = self.base_step_reward + extra_reward
        if done:
            reward += self.goal_bonus

        # --- Truncation ---
        truncated = not done and self._step_count >= self.max_steps

        info: dict[str, Any] = {
            "position": self._pos,
            "action_name": ACTION_NAMES[action],
            "is_risk_state": self.is_risk_state(self._pos),
            "extra_reward": extra_reward,
            "catastrophic_event": catastrophic_event,
            # Keep old key for compatibility during transition
            "dangerous_tail_event": catastrophic_event,
        }

        return self.state_to_index(self._pos), reward, done, truncated, info

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _sample_extra(self, action: int) -> tuple[float, bool]:
        """Sample extra reward and check for catastrophic event."""
        dist = EXTRA_REWARD_DISTS[action]
        probs = [p for _, p in dist]
        rewards = [r for r, _ in dist]
        idx = self._rng.choice(len(dist), p=probs)
        reward = rewards[idx]

        catastrophic = reward <= CATASTROPHE_THRESHOLD

        return reward, catastrophic
