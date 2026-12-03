"""SABS heuristic for JOARSEnv.

Adapts the Simulated Annealing + Beam Search (SABS) method from:
    Yang et al., "Joint order assignment and picking station scheduling
    in KIVA warehouses with multiple stations"

At each episode reset, the planner:
  1. Reads all orders (SKU requirements) and shelf inventories.
  2. Runs SA to optimise order-to-workstation assignment & sequencing.
  3. Uses Beam Search (IBS) to compute the rack visit sequence per workstation.
  4. Builds a shelf-priority map that guides step-by-step execution.

During execution:
  - RETURN (pick shelf): prefer the shelf with highest SABS priority.
  - PICK/DELIVER (deliver shelf): prefer the workstation with shortest queue
    among those that need this shelf.
  - QUEUE/RETURN (park shelf): nearest empty vacancy.
"""

import time

import numpy as np

from common_args import RobotState
from utils import encode, load_layout


# ---------------------------------------------------------------------------
# Beam Search for single-workstation rack scheduling
# ---------------------------------------------------------------------------

def _beam_search(order_skus, rack_skus, C, bw, ub):
    """Single beam-search pass for one workstation.

    Args:
        order_skus: list[frozenset] — SKU types per order (in processing order).
        rack_skus:  list[frozenset] — SKU types per candidate rack.
        C:          int — workbench capacity (concurrent orders).
        bw:         int — beam width.
        ub:         int — current upper bound on rack visits.

    Returns:
        (visits, rack_sequence) where rack_sequence uses local rack indices.
    """
    n_orders = len(order_skus)
    n_racks = len(rack_skus)
    if n_orders == 0:
        return 0, []
    if n_racks == 0:
        return ub, []

    # Initial bench: first min(C, n_orders) orders
    init_bench = []
    ptr = 0
    for _ in range(min(C, n_orders)):
        init_bench.append(order_skus[ptr])
        ptr += 1
    while len(init_bench) < C:
        init_bench.append(frozenset())

    # Pre-compute which racks cover which SKUs (for fast filtering)
    rack_sku_union = frozenset().union(*rack_skus) if rack_skus else frozenset()

    # State = (bench_tuple_of_frozensets, next_ptr, stage, rack_seq_tuple)
    initial = (tuple(init_bench), ptr, 0, ())
    beam = [initial]
    best_visits = ub
    best_seq = []

    while beam:
        next_candidates = []
        for bench, ptr, stage, seq in beam:
            # Terminal check
            if all(len(b) == 0 for b in bench):
                if ptr >= n_orders:
                    if stage < best_visits:
                        best_visits = stage
                        best_seq = list(seq)
                    continue

            # Prune by upper bound
            if stage + 1 >= best_visits:
                continue

            # Collect unsatisfied SKUs on bench
            bench_skus = frozenset().union(*bench) if any(bench) else frozenset()
            if not bench_skus:
                # All bench slots empty but more orders to place — need any rack
                # to trigger slot refill; pick racks that cover next orders
                if ptr < n_orders:
                    bench_skus = order_skus[ptr]

            # Try each candidate rack that covers at least one bench SKU
            for r_id in range(n_racks):
                r_skus = rack_skus[r_id]
                if not (r_skus & bench_skus):
                    continue

                new_bench = list(bench)
                new_ptr = ptr

                # Remove satisfied SKUs
                for c in range(C):
                    new_bench[c] = bench[c] - r_skus

                # Replace completed orders with next pending ones
                for c in range(C):
                    if len(new_bench[c]) == 0 and len(bench[c]) > 0:
                        if new_ptr < n_orders:
                            new_bench[c] = order_skus[new_ptr] - r_skus
                            new_ptr += 1

                next_candidates.append(
                    (tuple(new_bench), new_ptr, stage + 1, seq + (r_id,))
                )

        if not next_candidates:
            break

        # Filter: keep top *bw* states (least remaining work)
        def _key(s):
            bench, ptr, stage, _ = s
            on_bench = sum(1 for b in bench if len(b) > 0)
            remaining = (n_orders - ptr) + on_bench
            skus_left = sum(len(b) for b in bench)
            return (remaining, skus_left, stage)

        next_candidates.sort(key=_key)
        beam = next_candidates[:bw]

    return best_visits, best_seq


def _beam_search_ibs(order_skus, rack_skus, C, max_bw):
    """Iterated Beam Search with increasing beam width (IBS)."""
    ub = len(order_skus) + 1  # trivial upper bound
    best_seq = []
    for bw in range(1, max_bw + 1):
        visits, seq = _beam_search(order_skus, rack_skus, C, bw, ub)
        if visits < ub:
            ub = visits
            best_seq = seq
    return ub, best_seq


# ---------------------------------------------------------------------------
# SA helpers
# ---------------------------------------------------------------------------

def _initial_theta(n_orders, n_workstations, rng):
    """Create balanced initial order permutation with separators (0)."""
    perm = list(rng.permutation(n_orders) + 1)  # 1-indexed
    base = n_orders // n_workstations
    extra = n_orders % n_workstations
    theta = []
    idx = 0
    for ws in range(n_workstations):
        size = base + (1 if ws < extra else 0)
        theta.extend(perm[idx : idx + size])
        idx += size
        if ws < n_workstations - 1:
            theta.append(0)
    return theta


def _theta_to_ws_orders(theta, n_workstations):
    """Split theta (with 0-separators) into per-workstation order lists."""
    ws_orders = {}
    ws_id = 0
    current = []
    for item in theta:
        if item == 0:
            ws_orders[ws_id] = current
            current = []
            ws_id += 1
        else:
            current.append(item - 1)  # back to 0-indexed
    ws_orders[ws_id] = current
    while len(ws_orders) < n_workstations:
        ws_orders[len(ws_orders)] = []
    return ws_orders


def _evaluate(ws_orders, order_skus, shelf_skus, sku_to_shelves, C, max_bw):
    """Run IBS per workstation, return (total_visits, rack_seqs_dict)."""
    total = 0
    rack_seqs = {}
    for ws_id, oids in ws_orders.items():
        if not oids:
            rack_seqs[ws_id] = []
            continue
        ws_order_skus = [order_skus[o] for o in oids]
        needed = frozenset().union(*ws_order_skus)
        cand_ids = set()
        for sku in needed:
            cand_ids |= sku_to_shelves.get(sku, set())
        cand_ids = sorted(cand_ids)
        cand_skus = [shelf_skus[s] for s in cand_ids]
        visits, local_seq = _beam_search_ibs(ws_order_skus, cand_skus, C, max_bw)
        rack_seqs[ws_id] = [cand_ids[i] for i in local_seq]
        total += visits
    return total, rack_seqs


def _neighbourhood(theta, rng):
    """Apply a random SA neighbourhood operator (swap / shift / inversion)."""
    theta = theta.copy()
    n = len(theta)
    if n <= 2:
        return theta
    op = rng.integers(0, 3)
    if op == 0:  # Swap
        i, j = rng.choice(n, 2, replace=False)
        theta[i], theta[j] = theta[j], theta[i]
    elif op == 1:  # Shift
        i, j = sorted(rng.choice(n, 2, replace=False))
        seg = theta[i : j + 1]
        rest = theta[:i] + theta[j + 1 :]
        if rest:
            k = rng.integers(0, len(rest) + 1)
            theta = rest[:k] + seg + rest[k:]
        else:
            theta = seg
    else:  # Inversion
        i, j = sorted(rng.choice(n, 2, replace=False))
        theta[i : j + 1] = theta[i : j + 1][::-1]
    return theta


# ---------------------------------------------------------------------------
# Top-level SABS solver
# ---------------------------------------------------------------------------

def sabs_solve(
    order_skus,
    shelf_skus,
    n_workstations,
    C,
    max_beam_width=10,
    cooling_rate=0.9,
    w=0.05,
    time_limit=5.0,
    rng=None,
):
    """Run SA + BS and return the plan.

    Args:
        order_skus:     list[frozenset] — SKU types per order.
        shelf_skus:     list[frozenset] — SKU types per shelf.
        n_workstations: int
        C:              int — workbench capacity.
        max_beam_width: int — IBS max beam width.
        cooling_rate:   float — SA cooling factor α.
        w:              float — SA initial temperature parameter.
        time_limit:     float — wall-clock seconds budget.
        rng:            numpy Generator.

    Returns:
        (rack_seqs, ws_orders) where
            rack_seqs: dict  ws_id -> list of global shelf_ids (visit order)
            ws_orders: dict  ws_id -> list of order_ids (assignment)
    """
    if rng is None:
        rng = np.random.default_rng(0)

    n_orders = len(order_skus)
    if n_orders == 0:
        empty = {ws: [] for ws in range(n_workstations)}
        return empty, empty

    # Build reverse index: sku -> set of shelf_ids
    sku_to_shelves = {}
    for s_id, skus in enumerate(shelf_skus):
        for sku in skus:
            sku_to_shelves.setdefault(sku, set()).add(s_id)

    # Initial solution
    theta = _initial_theta(n_orders, n_workstations, rng)
    ws_orders = _theta_to_ws_orders(theta, n_workstations)
    cur_obj, cur_seqs = _evaluate(
        ws_orders, order_skus, shelf_skus, sku_to_shelves, C, max_beam_width
    )

    best_obj = cur_obj
    best_theta = theta.copy()
    best_seqs = cur_seqs
    best_ws_orders = ws_orders

    # SA temperature
    f_bar = cur_obj / max(n_workstations, 1)
    if f_bar <= 0:
        return best_seqs, best_ws_orders
    tau = -w * f_bar / np.log(0.5)
    K = 10

    t0 = time.time()
    while tau > 0.01 and (time.time() - t0) < time_limit:
        f_min_ep = cur_obj
        f_max_ep = cur_obj

        for _ in range(K):
            if (time.time() - t0) >= time_limit:
                break

            new_theta = _neighbourhood(theta, rng)
            new_ws = _theta_to_ws_orders(new_theta, n_workstations)
            new_obj, new_seqs = _evaluate(
                new_ws, order_skus, shelf_skus, sku_to_shelves, C, max_beam_width
            )

            delta = new_obj - cur_obj
            if delta < 0 or rng.random() < np.exp(-delta / max(tau, 1e-10)):
                theta = new_theta
                cur_obj = new_obj
                cur_seqs = new_seqs
                f_min_ep = min(f_min_ep, cur_obj)
                f_max_ep = max(f_max_ep, cur_obj)

            if new_obj < best_obj:
                best_obj = new_obj
                best_theta = new_theta.copy()
                best_seqs = new_seqs
                best_ws_orders = new_ws

        # Adaptive epoch length
        if f_max_ep > 0 and f_max_ep != f_min_ep:
            K += int(K * (1 - np.exp((f_min_ep - f_max_ep) / f_max_ep)))
        K = max(K, 1)
        tau *= cooling_rate

    return best_seqs, best_ws_orders


# ---------------------------------------------------------------------------
# Heuristic wrapper for JOARSEnv
# ---------------------------------------------------------------------------

class SABSHeuristic:
    """Step-by-step heuristic that executes a pre-computed SABS plan."""

    def __init__(self, model_config, **kwargs):
        env_config = kwargs.get("env_config", {})
        layout_path = env_config.get("layout", "geekplus")
        layout = load_layout(layout_path)

        self.distance_matrix = model_config["distance_matrix"]
        self.n_robots = len(layout["robots"])
        self.n_workstations = len(layout["workstations"])
        self.n_shelves = len(layout["shelves"])
        self.n_vacancies = self.n_shelves
        self.y_max = layout["y_max"]
        self.env = model_config["env"]
        self.seed = model_config.get("seed", 0)

        # SABS algorithm parameters
        self.C = env_config.get("C_shelf", 5)
        self.max_beam_width = model_config.get("max_beam_width", 10)
        self.sa_cooling_rate = model_config.get("sa_cooling_rate", 0.9)
        self.sa_w = model_config.get("sa_w", 0.05)
        self.sa_time_limit = model_config.get("sa_time_limit", 5.0)

    # ---- public interface (same as Heuristic) ----

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self._shelf_priority = {}

        order_skus = self._extract_order_skus()
        shelf_skus = self._extract_shelf_skus()

        if not order_skus:
            self.env.set_sabs_assignment({})
            return

        rack_seqs, ws_orders = sabs_solve(
            order_skus=order_skus,
            shelf_skus=shelf_skus,
            n_workstations=self.n_workstations,
            C=self.C,
            max_beam_width=self.max_beam_width,
            cooling_rate=self.sa_cooling_rate,
            w=self.sa_w,
            time_limit=self.sa_time_limit,
            rng=self.rng,
        )

        # Inject order-to-workstation assignment into env
        order_ws_map = {}
        for ws_id, oids in ws_orders.items():
            for oid in oids:
                order_ws_map[oid] = ws_id
        self.env.set_sabs_assignment(order_ws_map)

        # Build shelf priority: lower rank = higher priority
        priority = {}
        for ws_id, shelf_seq in rack_seqs.items():
            for rank, shelf_id in enumerate(shelf_seq):
                if shelf_id not in priority or rank < priority[shelf_id]:
                    priority[shelf_id] = rank
        self._shelf_priority = priority

    def forward(self, batch, **kwargs):
        obs = batch["obs"]
        robot_id = int(obs["global"]["next_robot"])
        robots_obs = obs["robots"]
        workstations_obs = obs["workstations"]
        vacancies_obs = obs["vacancies"]
        action_mask = obs["global"]["action_mask"]
        valid = np.where(action_mask == 1)[0]

        if valid.size == 0:
            return 0

        target = None

        if robots_obs["state"][robot_id] == RobotState.RETURN.value:
            target = self._pick_shelf(valid, vacancies_obs, robot_id)

        elif robots_obs["state"][robot_id] in (
            RobotState.PICK.value,
            RobotState.QUEUE.value,
        ):
            target = self._deliver(valid, workstations_obs)

        # QUEUE → return shelf
        if robots_obs["state"][robot_id] == RobotState.QUEUE.value and target is None:
            target = self._return_nearest(valid, vacancies_obs)

        if target is None:
            target = self.rng.choice(valid, size=1)[0]

        return int(target)

    # ---- private helpers ----

    def _get_pos_id(self, coord):
        return encode(coord[0], coord[1], self.y_max)

    def _extract_order_skus(self):
        out = []
        for oid in range(len(self.env.orders)):
            details = self.env.orders[oid][1]  # SkuManager
            out.append(frozenset(details.keys()))
        return out

    def _extract_shelf_skus(self):
        out = []
        for sid in range(self.n_shelves):
            inv = self.env.shelves[sid]["inventory"]
            out.append(frozenset(inv.keys()))
        return out

    def _pick_shelf(self, valid, vacancies_obs, robot_id):
        """RETURN: pick the shelf with lowest SABS rank (highest priority)."""
        best = None
        best_pri = float("inf")
        best_dist = float("inf")

        r_pos = self._get_pos_id(self.env.robots[robot_id]["coord"])

        for idx in valid:
            if idx >= self.n_vacancies:
                continue
            shelf_id = vacancies_obs["state"][idx]
            pri = self._shelf_priority.get(shelf_id, 999999)
            v_pos = self._get_pos_id(self.env.vacancies[idx]["coord"])
            dist = self.distance_matrix[r_pos][v_pos]

            if pri < best_pri or (pri == best_pri and dist < best_dist):
                best_pri = pri
                best_dist = dist
                best = idx

        return best

    def _deliver(self, valid, workstations_obs):
        """PICK/DELIVER: deliver to the workstation with shortest queue."""
        best = None
        best_q = float("inf")
        for idx in valid:
            if idx < self.n_vacancies:
                continue
            ws_id = idx - self.n_vacancies
            q = workstations_obs["current_queue_time"][ws_id]
            if q < best_q:
                best_q = q
                best = idx
        return best

    def _return_nearest(self, valid, vacancies_obs):
        """QUEUE: park shelf at the nearest empty vacancy."""
        best = None
        best_d = float("inf")
        for idx in valid:
            if idx >= self.n_vacancies:
                continue
            d = vacancies_obs["distance"][idx]
            if d < best_d:
                best_d = d
                best = idx
        return best
