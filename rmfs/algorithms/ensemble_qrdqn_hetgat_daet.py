"""
Ensemble QR-DQN with HGT Encoder for SOAR + DAET-Mask / EC-ROAA-Mask.

Replaces the scalar scoring head of HetGAT with K independent quantile
heads, producing N quantile values per action per ensemble member.
This enables:
  - Distributional RL: Q(s,a) = mean of quantile values
  - Deep Ensembles: K heads with independent init for epistemic uncertainty
  - DAET-Mask: three-stage cascade gating for action pruning (mean-Q based)
  - EC-ROAA-Mask: risk-oriented action abstraction (CVaR-based, soft mask)

Two masking strategies are available (mutually exclusive at runtime):

  DAET-Mask (compute_daet_mask):
    - Reference: argmax ensemble-mean Q
    - Equivalence: W₁ upper credible bound
    - Output: hard bool mask (True/False)

  EC-ROAA-Mask (compute_ec_roaa_mask):
    - Reference: argmax LCB-CVaR = mean(CVaR_m) - β·std(CVaR_m)
    - Equivalence: CVaR discrepancy |CVaR_m(ref) - CVaR_m(a)| ≤ ε_ρ
    - Output: soft float mask (1.0 = keep, η = suppressed)

Architecture:
  Shared HGT Backbone  →  K independent quantile heads  →  (B, K_heads, N_quantiles, N_actions)
                                                           ↓
                                                     mean over quantiles = Q-values
                                                     mean over heads = ensemble Q
                                                     std over heads / (|mean| + c) = CV (epistemic)
                                                     sorted lower-α quantiles = CVaR
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from algorithms.models import MLP
from common_args import env_attr
from utils import load_layout


class QuantileHead(nn.Module):
    """
    Maps (robot_embedding, candidate_embedding) → N quantile values.

    Takes a concatenation of the decision-maker's embedding (q) and
    each candidate's embedding (k), and produces N quantile values
    representing the return distribution for selecting that candidate.
    """

    def __init__(self, embed_dim: int, num_quantiles: int):
        super().__init__()
        self.num_quantiles = num_quantiles
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_quantiles),
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q: decision-maker embedding, (B, D)
            k: candidate embeddings, (B, N_cand, D)
        Returns:
            Quantile values, (B, N_cand, N_quantiles)
        """
        B, N, D = k.shape
        q_exp = q.unsqueeze(1).expand(-1, N, -1)   # (B, N, D)
        paired = torch.cat([q_exp, k], dim=-1)      # (B, N, 2D)
        return self.net(paired)                      # (B, N, N_quantiles)


class EnsembleQRDQNHetGAT(nn.Module):
    """
    Ensemble QR-DQN model with HGT encoder for SOAR.

    Shares a single HGT backbone for computational efficiency, with
    K independently initialised quantile heads for ensemble diversity.
    Each head outputs N quantile values per action candidate.

    Config keys (ensemble + distributional):
        num_heads           (5)     K: number of ensemble members
        num_quantiles       (32)    N: quantile atoms per head
        embed_dim           (128)   HGT embedding dimension
        num_layers          (3)     HGT message-passing layers
        nhead               (4)     GAT attention heads
        dropout             (0.0)   GAT dropout

    Config keys (DAET-Mask):
        tau_ep              (0.1)   epistemic CV threshold (Gate 2)
        delta               (0.5)   Q-value margin (Gate 2 heuristic)
        epsilon_w           (0.3)   Wasserstein ROPE radius (Gate 3)
        alpha               (0.95)  credibility level for UCB test

    Config keys (EC-ROAA-Mask):
        cvar_alpha          (0.1)   CVaR tail fraction
        epsilon_rho         (1.0)   CVaR ROPE radius for equivalence
        reference_lcb_beta  (1.0)   LCB conservatism coefficient
        ensemble_quantile_q (1.0)   quantile of discrepancy distribution
        eta                 (0.05)  soft mask suppression factor
    """

    def __init__(self, model_config: dict):
        super().__init__()
        self.model_config = model_config
        layout = load_layout(model_config.get("layout"))

        self.n_robots = len(layout["robots"])
        if model_config.get("n_robots"):
            self.n_robots = int(model_config["n_robots"])
        self.n_workstations = len(layout["workstations"])
        self.n_shelves = len(layout["shelves"])
        self.n_vacancies = self.n_shelves

        self.device = model_config.get("device", "cpu")
        self.embed_dim = int(model_config.get("embed_dim", 128))
        self.soft_allocate = bool(model_config.get("soft_allocate", True))

        self.num_layers = int(model_config.get("num_layers", 3))
        self.heads = int(model_config.get("nhead", 4))
        self.dropout = float(model_config.get("dropout", 0.0))

        # --- Ensemble + Distributional hypers ---
        self.num_ensemble_heads = int(model_config.get("num_heads", 5))
        self.num_quantiles = int(model_config.get("num_quantiles", 32))

        # --- DAET-Mask hypers ---
        self.tau_ep = float(model_config.get("tau_ep", 0.1))
        self.delta = float(model_config.get("delta", 0.5))
        self.epsilon_w = float(model_config.get("epsilon_w", 0.3))
        self.alpha_credibility = float(model_config.get("alpha", 0.95))
        self.prune_starts = int(model_config.get("prune_starts", 0))
        self.daet_active = False  # toggled by training script when step >= prune_starts

        # --- EC-ROAA-Mask hypers ---
        self.cvar_alpha = float(model_config.get("cvar_alpha", 0.1))
        self.epsilon_rho = float(model_config.get("epsilon_rho", 1.0))
        self.reference_lcb_beta = float(model_config.get("reference_lcb_beta", 1.0))
        self.ensemble_quantile_q = float(model_config.get("ensemble_quantile_q", 1.0))
        self.eta = float(model_config.get("eta", 0.05))
        self.ec_roaa_active = False  # toggled by training script

        # --- Fixed quantile midpoints τ_i = (2i-1)/(2N) ---
        taus = torch.arange(1, self.num_quantiles + 1, dtype=torch.float32)
        self.register_buffer(
            "quantile_midpoints",
            (2 * taus - 1) / (2 * self.num_quantiles),
        )

        # ================================================================
        # Shared HGT Backbone (identical to HetGAT)
        # ================================================================
        from torch_geometric.nn import GATv2Conv, HeteroConv

        self.robot_state_emb = nn.Embedding(env_attr.n_robot_state, self.embed_dim)
        self.vacancy_state_emb = nn.Embedding(4, self.embed_dim)
        self.stage_emb = nn.Embedding(env_attr.n_robot_state, self.embed_dim)

        if self.soft_allocate:
            self.rob_mlp = MLP(5, self.embed_dim)
            self.vac_mlp = MLP(6, self.embed_dim)
            self.ws_mlp = MLP(7, self.embed_dim)
        else:
            self.rob_mlp = MLP(3, self.embed_dim)
            self.vac_mlp = MLP(4, self.embed_dim)
            self.ws_mlp = MLP(6, self.embed_dim)

        def gat(edge_dim: int):
            return GATv2Conv(
                in_channels=self.embed_dim,
                out_channels=self.embed_dim // self.heads,
                heads=self.heads,
                edge_dim=edge_dim if edge_dim > 0 else None,
                dropout=self.dropout,
                add_self_loops=False,
            )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(self.num_layers):
            self.convs.append(HeteroConv(
                {
                    ("stage", "to", "rob"): gat(edge_dim=0),
                    ("stage", "to", "vac"): gat(edge_dim=0),
                    ("stage", "to", "ws"):  gat(edge_dim=0),
                    ("rob", "to", "vac"):   gat(edge_dim=1),
                    ("rob", "to", "ws"):    gat(edge_dim=1),
                    ("vac", "rev_to", "rob"): gat(edge_dim=1),
                    ("ws",  "rev_to", "rob"): gat(edge_dim=1),
                    ("vac", "to", "ws"):      gat(edge_dim=1),
                    ("ws",  "rev_to", "vac"): gat(edge_dim=1),
                },
                aggr="sum",
            ))
            self.norms.append(nn.ModuleDict({
                "rob": nn.LayerNorm(self.embed_dim),
                "vac": nn.LayerNorm(self.embed_dim),
                "ws":  nn.LayerNorm(self.embed_dim),
                "stage": nn.LayerNorm(self.embed_dim),
            }))

        # ================================================================
        # K Independent Quantile Heads (ensemble diversity)
        # ================================================================
        self.quantile_heads = nn.ModuleList([
            QuantileHead(self.embed_dim, self.num_quantiles)
            for _ in range(self.num_ensemble_heads)
        ])

        # ================================================================
        # Value head (critic, shared, scalar — same as original HetGAT)
        # ================================================================
        self.value_head = nn.Linear(3, 1)

        self.register_buffer("neg_inf", torch.tensor(-1e9, dtype=torch.float32))

    # ==================================================================
    # Reuse HetGAT's graph construction (delegated to avoid duplication)
    # ==================================================================

    def _vac_state_id(self, vac_state_raw: torch.Tensor) -> torch.Tensor:
        s = vac_state_raw
        out = torch.full_like(s, 3)
        out = torch.where(s < self.n_shelves, torch.zeros_like(out), out)
        out = torch.where((s >= self.n_shelves) & (s < 2 * self.n_shelves),
                          torch.ones_like(out), out)
        out = torch.where((s >= 2 * self.n_shelves) & (s < 3 * self.n_shelves),
                          torch.full_like(out, 2), out)
        return out.clamp_(0, 3)

    def _encode(self, batch):
        """
        Run the shared HGT backbone on the batch.

        Returns:
            h_rob:  (B, R, D) — robot embeddings
            h_vac:  (B, K, D) — vacancy (shelf) candidate embeddings
            h_ws:   (B, W, D) — workstation embeddings
            aux:    dict with selected_idx, next_robot, next_state, B, K, W, R
        """
        from torch_geometric.data import HeteroData

        device = self.device
        robots = batch["robots"]
        ws_data = batch["workstations"]
        shelves = batch["shelves"]
        vacancies = batch["vacancies"]
        glob = batch["global"]

        lengths = glob["len"].to(device)
        K = max(1, int(lengths.max().item()))

        B = robots["state"].size(0)
        R = self.n_robots
        W = self.n_workstations

        # --- Node features (same as HetGAT._build_batched_graph_vectorized) ---
        raw_sel_idx = glob["selected_idx"].long().to(device)
        if raw_sel_idx.size(1) < K:
            padding = torch.zeros((B, K - raw_sel_idx.size(1)),
                                  dtype=torch.long, device=device)
            selected_idx = torch.cat([raw_sel_idx, padding], dim=1)
        else:
            selected_idx = raw_sel_idx[:, :K]

        def gather_bk(src, idx):
            if src.dim() == 3:
                idx_exp = idx.unsqueeze(-1).expand(-1, -1, src.size(-1))
                return torch.gather(src, 1, idx_exp)
            return torch.gather(src, 1, idx)

        vac_state = gather_bk(vacancies["state"].to(device), selected_idx)
        vac_coord = gather_bk(vacancies["coord"].to(device), selected_idx)
        vac_dist = gather_bk(vacancies["distance"].to(device), selected_idx).unsqueeze(-1)

        shelf_idx = vac_state.clamp_max(self.n_shelves)
        vac_numreq = gather_bk(shelves["num_requests"].to(device), shelf_idx).unsqueeze(-1)
        vac_feat = torch.cat([vac_coord, vac_dist, vac_numreq], dim=-1)
        if self.soft_allocate:
            vac_v = gather_bk(shelves["v"].to(device), shelf_idx).unsqueeze(-1)
            vac_soft = gather_bk(shelves["soft_orders_cnt"].to(device), shelf_idx).unsqueeze(-1)
            vac_feat = torch.cat([vac_feat, vac_v, vac_soft], dim=-1)

        vac_x = (self.vac_mlp(vac_feat.view(B * K, -1))
                 + self.vacancy_state_emb(self._vac_state_id(vac_state.view(B * K))))

        ws_coord = ws_data["coord"].to(device)
        ws_dist = ws_data["distance"].to(device).unsqueeze(-1)
        ws_numreq = ws_data["num_requests"].to(device).unsqueeze(-1)
        ws_cost = ws_data["cost"].to(device).unsqueeze(-1)
        ws_load = ws_data["load"].to(device).unsqueeze(-1)
        ws_feat = torch.cat([ws_coord, ws_dist, ws_numreq, ws_cost, ws_load], dim=-1)
        if self.soft_allocate:
            ws_v = ws_data["v"].to(device).unsqueeze(-1)
            ws_feat = torch.cat([ws_feat, ws_v], dim=-1)
        ws_x = self.ws_mlp(ws_feat.view(B * W, -1))

        rob_coord = robots["coord"].to(device)
        rob_state = robots["state"].to(device)
        rob_shelf = robots["shelf"].to(device).clamp_max(self.n_shelves)
        rob_numreq = gather_bk(shelves["num_requests"].to(device), rob_shelf).unsqueeze(-1)
        rob_feat = torch.cat([rob_coord, rob_numreq], dim=-1)
        if self.soft_allocate:
            rob_v = gather_bk(shelves["v"].to(device), rob_shelf).unsqueeze(-1)
            rob_soft = gather_bk(shelves["soft_orders_cnt"].to(device), rob_shelf).unsqueeze(-1)
            rob_feat = torch.cat([rob_feat, rob_v, rob_soft], dim=-1)
        rob_x = (self.rob_mlp(rob_feat.view(B * R, -1))
                 + self.robot_state_emb(rob_state.view(B * R)))

        next_robot = glob["next_robot"].long().to(device)
        next_state = rob_state.gather(1, next_robot.unsqueeze(1)).squeeze(1)
        stage_x = self.stage_emb(next_state)

        # --- Build heterogeneous graph ---
        data = HeteroData()
        data["vac"].x = vac_x
        data["ws"].x = ws_x
        data["rob"].x = rob_x
        data["stage"].x = stage_x

        # --- Edge construction (same as HetGAT) ---
        batch_ids = torch.arange(B, device=device)

        # Stage → all
        data[("stage", "to", "vac")].edge_index = torch.stack([
            batch_ids.repeat_interleave(K),
            torch.arange(B * K, device=device)], dim=0)
        data[("stage", "to", "ws")].edge_index = torch.stack([
            batch_ids.repeat_interleave(W),
            torch.arange(B * W, device=device)], dim=0)
        data[("stage", "to", "rob")].edge_index = torch.stack([
            batch_ids.repeat_interleave(R),
            torch.arange(B * R, device=device)], dim=0)

        # Rob ↔ Vac (all-to-all)
        r_idx = torch.arange(R, device=device)
        k_idx = torch.arange(K, device=device)
        grid_r, grid_k = torch.meshgrid(r_idx, k_idx, indexing='ij')
        base_src_r = grid_r.flatten()
        base_dst_v = grid_k.flatten()
        block_idx = torch.arange(B, device=device).view(-1, 1)
        num_rv = R * K
        src_off_r = (block_idx * R).flatten().repeat_interleave(num_rv)
        dst_off_v = (block_idx * K).flatten().repeat_interleave(num_rv)
        full_src_r = base_src_r.repeat(B) + src_off_r
        full_dst_v = base_dst_v.repeat(B) + dst_off_v
        data[("rob", "to", "vac")].edge_index = torch.stack([full_src_r, full_dst_v], dim=0)
        data[("vac", "rev_to", "rob")].edge_index = torch.stack([full_dst_v, full_src_r], dim=0)
        drv = (rob_coord.unsqueeze(2) - vac_coord.unsqueeze(1)).abs().sum(dim=-1)
        data[("rob", "to", "vac")].edge_attr = drv.view(-1, 1)
        data[("vac", "rev_to", "rob")].edge_attr = drv.view(-1, 1)

        # Rob ↔ WS (all-to-all)
        w_idx = torch.arange(W, device=device)
        grid_r_w, grid_w = torch.meshgrid(r_idx, w_idx, indexing='ij')
        base_src_rw = grid_r_w.flatten()
        base_dst_w = grid_w.flatten()
        num_rw = R * W
        src_off_rw = (block_idx * R).flatten().repeat_interleave(num_rw)
        dst_off_w = (block_idx * W).flatten().repeat_interleave(num_rw)
        data[("rob", "to", "ws")].edge_index = torch.stack([
            base_src_rw.repeat(B) + src_off_rw,
            base_dst_w.repeat(B) + dst_off_w], dim=0)
        data[("ws", "rev_to", "rob")].edge_index = torch.stack([
            base_dst_w.repeat(B) + dst_off_w,
            base_src_rw.repeat(B) + src_off_rw], dim=0)
        drw = (rob_coord.unsqueeze(2) - ws_coord.unsqueeze(1)).abs().sum(dim=-1)
        data[("rob", "to", "ws")].edge_attr = drw.view(-1, 1)
        data[("ws", "rev_to", "rob")].edge_attr = drw.view(-1, 1)

        # Vac ↔ WS (all-to-all)
        grid_kw, grid_wk = torch.meshgrid(k_idx, w_idx, indexing='ij')
        base_src_kw = grid_kw.flatten()
        base_dst_wk = grid_wk.flatten()
        num_vw = K * W
        src_off_kw = (block_idx * K).flatten().repeat_interleave(num_vw)
        dst_off_wk = (block_idx * W).flatten().repeat_interleave(num_vw)
        data[("vac", "to", "ws")].edge_index = torch.stack([
            base_src_kw.repeat(B) + src_off_kw,
            base_dst_wk.repeat(B) + dst_off_wk], dim=0)
        data[("ws", "rev_to", "vac")].edge_index = torch.stack([
            base_dst_wk.repeat(B) + dst_off_wk,
            base_src_kw.repeat(B) + src_off_kw], dim=0)
        dvw = (vac_coord.unsqueeze(2) - ws_coord.unsqueeze(1)).abs().sum(dim=-1)
        data[("vac", "to", "ws")].edge_attr = dvw.view(-1, 1)
        data[("ws", "rev_to", "vac")].edge_attr = dvw.view(-1, 1)

        # --- Message passing ---
        edge_attr_dict = {}
        for et in data.edge_types:
            store = data[et]
            if hasattr(store, "edge_attr") and store.edge_attr is not None:
                edge_attr_dict[et] = store.edge_attr

        x_dict = data.x_dict
        for li, conv in enumerate(self.convs):
            x_new = conv(x_dict, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
            x_out = {}
            for nt, x_old in x_dict.items():
                if nt in x_new and x_new[nt] is not None:
                    x_out[nt] = self.norms[li][nt](x_new[nt] + x_old)
                else:
                    x_out[nt] = x_old
            x_dict = x_out

        # --- Reshape ---
        D = self.embed_dim
        h_rob = x_dict["rob"].view(B, R, D)
        h_ws = x_dict["ws"].view(B, W, D)
        h_vac = x_dict["vac"].view(B, K, D)

        aux = {
            "selected_idx": selected_idx,
            "next_robot": next_robot,
            "next_state": next_state,
            "B": B, "K": K, "W": W, "R": R,
        }
        return h_rob, h_vac, h_ws, aux

    # ==================================================================
    # Quantile outputs from K ensemble heads
    # ==================================================================

    def _get_ensemble_quantiles(self, batch):
        """
        Run the shared encoder + K quantile heads.

        Returns:
            quantiles_vac: (K_heads, B, K_cand, N_quantiles) — vacancy candidates
            quantiles_ws:  (K_heads, B, W, N_quantiles) — workstation candidates
            aux: dict from encoder
        """
        h_rob, h_vac, h_ws, aux = self._encode(batch)
        B, K_cand, D = h_vac.shape
        W = aux["W"]
        device = h_rob.device
        next_robot = aux["next_robot"]

        # Decision-maker embedding: the robot that triggered the event.
        q = h_rob[torch.arange(B, device=device), next_robot]  # (B, D)

        # Each ensemble head produces quantile values for all candidates.
        all_vac_q = []
        all_ws_q = []
        for head in self.quantile_heads:
            all_vac_q.append(head(q, h_vac))   # (B, K_cand, N_quantiles)
            all_ws_q.append(head(q, h_ws))     # (B, W, N_quantiles)

        quantiles_vac = torch.stack(all_vac_q, dim=0)  # (K_heads, B, K_cand, N_q)
        quantiles_ws = torch.stack(all_ws_q, dim=0)    # (K_heads, B, W, N_q)

        return quantiles_vac, quantiles_ws, aux

    def _quantiles_to_logits(self, quantiles_vac, quantiles_ws, aux, batch):
        """
        Convert ensemble quantile values → action logits (ensemble-mean Q).

        Returns:
            logits: (B, n_vacancies + n_workstations) — full action logits
        """
        B = aux["B"]
        device = quantiles_vac.device

        # Q-values: mean over quantiles, then mean over ensemble heads.
        q_vac = quantiles_vac.mean(dim=3).mean(dim=0)  # (B, K_cand)
        q_ws = quantiles_ws.mean(dim=3).mean(dim=0)    # (B, W)

        # Scatter vacancy Q-values into full action space.
        full = torch.full(
            (B, self.n_vacancies + self.n_workstations),
            self.neg_inf.item(), device=device, dtype=q_vac.dtype,
        )
        full.scatter_(1, aux["selected_idx"], q_vac)
        full[:, self.n_vacancies:] = q_ws

        # Add heuristic bias (from SOAR's phase knowledge).
        full = full + batch["global"]["heuristic_scores"].to(device)

        # Apply action mask.
        if "action_mask" in batch["global"]:
            mask = batch["global"]["action_mask"].to(device).bool()
            full = full.masked_fill(~mask, self.neg_inf.to(full.dtype))

        return full

    # ==================================================================
    # Auxiliary: map global action indices to local (K_cand + W) space
    # ==================================================================

    def _map_actions_to_local(self, actions, selected_idx, K_cand):
        """
        Map global action indices to local (K_cand + W) indices.

        For vacancy actions (a < n_vacancies): find position in selected_idx.
        For workstation actions (a >= n_vacancies): offset by K_cand.

        Args:
            actions:      (B,) global action indices
            selected_idx: (B, K_cand) the Top-K vacancy indices
            K_cand:       int, number of vacancy candidates

        Returns:
            (B,) local action indices in [0, K_cand + W)
        """
        is_ws = actions >= self.n_vacancies
        ws_local = K_cand + (actions - self.n_vacancies)

        # For vacancy actions: find which local index k has selected_idx[b,k] == a
        match = (selected_idx == actions.unsqueeze(1))  # (B, K_cand)
        # argmax returns 0 for all-False rows (no match) — safe because
        # if the action is a ws, we use ws_local via torch.where below.
        vac_local = match.float().argmax(dim=1)  # (B,)

        return torch.where(is_ws, ws_local, vac_local)

    # ==================================================================
    # Distributional QR-DQN auxiliary loss
    # ==================================================================

    def compute_qr_loss(self, obs, actions, next_obs, rewards, dones,
                        kappa: float = 1.0, dt: torch.Tensor = None,
                        gamma: float = None, target_agent=None):
        """
        Compute the Quantile Huber Loss as an auxiliary distributional
        objective, preventing quantile collapse under PPO training.

        Without this loss, all N quantiles converge to the same mean
        value (since PPO's value loss only sees the mean Q), destroying
        the aleatoric uncertainty information needed for DAET-Mask's
        W₁ distance calculations.

        Args:
            obs:      batch dict for current states
            actions:  (B,) global action indices taken
            next_obs: batch dict for next states
            rewards:  (B,) rewards received
            dones:    (B,) termination flags (1 = terminal)
            kappa:    Huber loss threshold (default 1.0)
            target_agent: (optional) EMA target network for stable
                bootstrapping.  If None, falls back to self (online net).

        Returns:
            Scalar loss averaged across K heads, B samples, and N quantiles.
        """
        device = self.device
        if gamma is None:
            gamma = getattr(self, 'gamma', 0.999)

        # =============================================================
        # 1. Current quantiles for the taken actions
        # =============================================================
        quantiles_vac, quantiles_ws, aux = self._get_ensemble_quantiles(obs)
        K_cand = aux["K"]
        B = aux["B"]

        # Combine into local action space: (K_heads, B, K_cand+W, N_q)
        quantiles_all = torch.cat([quantiles_vac, quantiles_ws], dim=2)

        # Map global actions to local indices
        local_actions = self._map_actions_to_local(
            actions.to(device), aux["selected_idx"], K_cand
        )

        # Gather quantiles for the taken action: (K_heads, B, 1, N_q) → (K_heads, B, N_q)
        idx = local_actions.view(1, B, 1, 1).expand(
            self.num_ensemble_heads, -1, -1, self.num_quantiles
        )
        current_q = quantiles_all.gather(2, idx).squeeze(2)  # (K_heads, B, N_q)

        # =============================================================
        # 2. Target quantiles (no gradient) — use target network if given
        # =============================================================
        tgt_net = target_agent if target_agent is not None else self
        with torch.no_grad():
            tgt_vac, tgt_ws, tgt_aux = tgt_net._get_ensemble_quantiles(next_obs)
            tgt_all = torch.cat([tgt_vac, tgt_ws], dim=2)
            tgt_K = tgt_aux["K"]

            # Greedy next action via ensemble-mean Q + mask + heuristic
            tgt_q_mean = tgt_all.mean(dim=3).mean(dim=0)  # (B, N_cand)

            global_mask = next_obs["global"]["action_mask"].to(device).bool()
            global_heur = next_obs["global"]["heuristic_scores"].to(device)
            local_mask = torch.cat([
                global_mask.gather(1, tgt_aux["selected_idx"]),
                global_mask[:, self.n_vacancies:]
            ], dim=1)
            local_heur = torch.cat([
                global_heur.gather(1, tgt_aux["selected_idx"]),
                global_heur[:, self.n_vacancies:]
            ], dim=1)

            tgt_q_eval = (tgt_q_mean + local_heur).masked_fill(
                ~local_mask, float('-inf')
            )
            best_next = tgt_q_eval.argmax(dim=1)  # (B,)

            # Gather target quantiles for greedy action
            idx_tgt = best_next.view(1, B, 1, 1).expand(
                self.num_ensemble_heads, -1, -1, self.num_quantiles
            )
            next_q = tgt_all.gather(2, idx_tgt).squeeze(2)  # (K_heads, B, N_q)

            # Distributional Bellman target: T_j = r + γ * q_j(s', a*) * (1 - done)
            r = rewards.to(device).view(1, B, 1)        # (1, B, 1)
            d = dones.to(device).float().view(1, B, 1)  # (1, B, 1)

            if dt is not None:
                # SMDP Time-Aware Discounting
                gamma_tensor = torch.pow(gamma, dt.to(device)).view(1, B, 1)
            else:
                gamma_tensor = gamma

            targets = r + gamma_tensor * next_q * (1.0 - d)    # (K_heads, B, N_q)

        # =============================================================
        # 3. Quantile Huber Loss  (pairwise across N × N)
        #
        #   predicted θ_i: (K, B, N, 1)   — i-th quantile of current
        #   target Tθ_j:   (K, B, 1, N)   — j-th quantile of target
        #   δ_{ij} = Tθ_j − θ_i:  (K, B, N, N)
        #
        #   ρ^κ_{τ_i}(δ) = |τ_i − 𝟙(δ<0)| · L_κ(δ) / κ
        # =============================================================
        predicted = current_q.unsqueeze(-1)   # (K, B, N, 1)
        target = targets.unsqueeze(2)          # (K, B, 1, N)
        td_errors = target - predicted         # (K, B, N_pred, N_target)

        # Huber loss (element-wise)
        huber = torch.where(
            td_errors.abs() <= kappa,
            0.5 * td_errors.pow(2),
            kappa * (td_errors.abs() - 0.5 * kappa),
        )

        # Asymmetric quantile weighting: τ_i along the predicted axis
        tau = self.quantile_midpoints.view(1, 1, -1, 1)  # (1, 1, N, 1)
        quantile_weight = torch.abs(tau - (td_errors.detach() < 0).float())

        # Aggregate:
        #   sum over N_target (dim=3)  → (K, B, N_pred)
        #   mean over N_pred (dim=2)   → (K, B)
        #   mean over B (dim=1)        → (K,)
        #   mean over K heads (dim=0)  → scalar
        loss = (quantile_weight * huber / kappa
                ).sum(dim=3).mean(dim=2).mean(dim=1).mean(dim=0)

        return loss

    def get_action_and_value(self, batch, action=None, ec_roaa_soft_mask=None):
        """PPO-compatible interface: sample action + compute value.

        Args:
            batch: observation dict from the environment.
            action: if provided, compute log_prob for this action instead
                of sampling a new one.
            ec_roaa_soft_mask: (B, n_actions) float tensor, optional.
                If provided, applies logits += log(soft_mask) before
                action sampling / log_prob computation.  Must be the
                SAME mask during both rollout and PPO epoch to avoid
                the "mask shift" problem.
        """
        quantiles_vac, quantiles_ws, aux = self._get_ensemble_quantiles(batch)
        logits = self._quantiles_to_logits(quantiles_vac, quantiles_ws, aux, batch)

        # Apply EC-ROAA soft mask if provided
        if ec_roaa_soft_mask is not None:
            logits = logits + torch.log(ec_roaa_soft_mask.to(logits.device).clamp(min=1e-8))

        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()

        device = logits.device
        value_feat = torch.cat([
            batch["global"]["num_orders_rest"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_soft_orders"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_requests"].to(device).unsqueeze(-1),
        ], dim=-1)
        value = self.value_head(value_feat)

        return action, probs.log_prob(action), probs.entropy(), value

    def get_logits(self, batch):
        """Return raw logits (no DAET mask — used for evaluation)."""
        quantiles_vac, quantiles_ws, aux = self._get_ensemble_quantiles(batch)
        return self._quantiles_to_logits(quantiles_vac, quantiles_ws, aux, batch)

    def get_value(self, batch, **kwargs):
        device = self.device
        value_feat = torch.cat([
            batch["global"]["num_orders_rest"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_soft_orders"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_requests"].to(device).unsqueeze(-1),
        ], dim=-1)
        return self.value_head(value_feat)

    # ==================================================================
    # DAET-Mask: Three-Stage Cascade Gating
    # ==================================================================

    @torch.no_grad()
    def compute_daet_mask(self, batch, quantiles_vac=None,
                          quantiles_ws=None, aux=None):
        """
        Compute a per-event transient action mask via three-stage gating.

        Stage 1 (Heuristic Top-K): Already applied — batch contains only
            the Top-K vacancy candidates from Soft Allocation.
        Stage 2 (Epistemic Gate): CV-based — reject pruning if the
            ensemble disagrees too much (high uncertainty).
        Stage 3 (W₁ Equivalence): Upper credible bound test — prune
            candidates whose return distributions are ε-equivalent to
            the greedy action's.

        If quantiles_vac / quantiles_ws / aux are provided, reuses them
        (avoids a second stochastic forward pass through the backbone).

        Returns:
            daet_mask: (B, n_vacancies + n_workstations) bool tensor.
                       True = keep, False = pruned.
        """
        if quantiles_vac is None:
            quantiles_vac, quantiles_ws, aux = self._get_ensemble_quantiles(batch)
        B = aux["B"]
        K_cand = aux["K"]
        W = aux["W"]
        device = quantiles_vac.device
        K_heads = self.num_ensemble_heads

        # --- Combine vac + ws quantiles into unified action space ---
        # quantiles_vac: (K_heads, B, K_cand, N_q)
        # quantiles_ws:  (K_heads, B, W, N_q)
        # We work per-sample, over the Top-K + W candidates.
        quantiles_all = torch.cat([quantiles_vac, quantiles_ws], dim=2)
        # (K_heads, B, K_cand + W, N_q)
        N_cand_total = K_cand + W

        # --- Q-values per head ---
        q_per_head = quantiles_all.mean(dim=3)  # (K_heads, B, N_cand_total)
        q_mean = q_per_head.mean(dim=0)         # (B, N_cand_total)
        q_std = q_per_head.std(dim=0)           # (B, N_cand_total)

        # --- CV (scale-invariant epistemic uncertainty) ---
        c_stab = 1.0
        u_ep = q_std / (q_mean.abs() + c_stab)  # (B, N_cand_total)

        # ==========================================================
        # Apply action mask and heuristic scores BEFORE argmax.
        #
        # Without this, a_star could point to an illegal action for
        # the current event phase (e.g., a workstation during an Idle
        # event where only shelf pick-ups are legal).  Using an
        # illegal action as the equivalence benchmark would cause
        # catastrophic mis-pruning of all legal candidates.
        # ==========================================================
        # 1. Fetch global mask and heuristic
        global_mask = batch["global"]["action_mask"].to(device).bool()
        global_heur = batch["global"]["heuristic_scores"].to(device)

        # 2. Map global indices to local (K_cand + W) space
        local_mask_vac = global_mask.gather(1, aux["selected_idx"])
        local_mask_ws = global_mask[:, self.n_vacancies:]
        local_mask = torch.cat([local_mask_vac, local_mask_ws], dim=1)

        local_heur_vac = global_heur.gather(1, aux["selected_idx"])
        local_heur_ws = global_heur[:, self.n_vacancies:]
        local_heur = torch.cat([local_heur_vac, local_heur_ws], dim=1)

        # 3. Apply to q_mean to find the TRUE a_star for the current phase
        q_mean_eval = q_mean + local_heur
        q_mean_eval = q_mean_eval.masked_fill(~local_mask, float('-inf'))
        a_star = q_mean_eval.argmax(dim=1)  # (B,)

        # --- Build mask: start with all True (keep) ---
        keep_mask = torch.ones(B, N_cand_total, dtype=torch.bool, device=device)

        for b in range(B):
            a_best = a_star[b].item()
            u_best = u_ep[b, a_best].item()
            q_best = q_mean[b, a_best].item()

            for a_i in range(N_cand_total):
                if a_i == a_best:
                    continue  # never prune the greedy action

                # Gate 2: Epistemic Confidence (CV)
                if max(u_best, u_ep[b, a_i].item()) > self.tau_ep:
                    continue  # uncertain → keep

                # Gate 2b: Q-Value Heuristic
                if abs(q_best - q_mean[b, a_i].item()) > self.delta:
                    continue  # clearly inferior → no need to prune

                # Gate 3: W₁ upper credible bound
                q_star_quantiles = quantiles_all[:, b, a_best, :]  # (K_heads, N_q)
                q_i_quantiles = quantiles_all[:, b, a_i, :]        # (K_heads, N_q)
                w1_samples = (q_star_quantiles - q_i_quantiles).abs().mean(dim=1)

                upper_bound = torch.quantile(
                    w1_samples.float(), q=self.alpha_credibility
                ).item()

                if upper_bound <= self.epsilon_w:
                    keep_mask[b, a_i] = False  # prune: ε-equivalent

        # --- Scatter back to full action space ---
        # Start from environment action mask (not all-True) to ensure
        # illegal actions are never kept, even if not in Top-K candidates.
        orig_mask = batch["global"]["action_mask"].to(device).bool()
        full_mask = orig_mask.clone()
        # Vacancy candidates: scatter using selected_idx
        vac_keep = keep_mask[:, :K_cand]
        full_mask.scatter_(1, aux["selected_idx"], vac_keep)
        # Workstation candidates
        full_mask[:, self.n_vacancies:] = keep_mask[:, K_cand:]
        # Re-AND with original mask: scatter/assignment above can flip
        # illegal False→True when keep_mask defaults to True for actions
        # the environment disallows.  This guarantees safety.
        full_mask &= orig_mask

        return full_mask

    # ==================================================================
    # EC-ROAA Mask: Risk-Oriented Action Abstraction
    # ==================================================================

    def _compute_cvar_per_head(self, quantiles_all):
        """Compute per-head CVaR from ensemble quantiles.

        Args:
            quantiles_all: (K_heads, B, N_cand, N_quantiles)

        Returns:
            cvar_per_head: (K_heads, B, N_cand) — CVaR_alpha per head
        """
        alpha_k = max(1, int(self.cvar_alpha * self.num_quantiles))
        sorted_q, _ = quantiles_all.sort(dim=3)
        return sorted_q[:, :, :, :alpha_k].mean(dim=3)

    @torch.no_grad()
    def compute_ec_roaa_mask(self, batch, quantiles_vac=None,
                             quantiles_ws=None, aux=None):
        """
        Compute a per-event soft action mask via EC-ROAA gating.

        Unlike DAET's mean-Q reference and W₁ equivalence test, EC-ROAA:
          1. Selects reference action via LCB-CVaR (risk-oriented).
          2. Tests equivalence via CVaR discrepancy across ensemble members.
          3. Returns a soft mask (float tensor with eta/1.0 values) instead
             of a hard bool mask.

        The soft mask is applied as: logits += log(soft_mask), which
        suppresses masked actions by log(eta) ≈ -3.0 rather than -inf.

        If quantiles_vac / quantiles_ws / aux are provided, reuses them
        (avoids a second forward pass through the backbone).

        Args:
            batch: observation dict from the environment.
            quantiles_vac: (K_heads, B, K_cand, N_q) precomputed, optional.
            quantiles_ws:  (K_heads, B, W, N_q) precomputed, optional.
            aux: encoder auxiliary dict, optional.

        Returns:
            soft_mask: (B, n_vacancies + n_workstations) float tensor.
                       1.0 = keep, eta = suppressed.
        """
        if quantiles_vac is None:
            quantiles_vac, quantiles_ws, aux = self._get_ensemble_quantiles(batch)
        B = aux["B"]
        K_cand = aux["K"]
        W = aux["W"]
        device = quantiles_vac.device

        # --- Combine vac + ws quantiles ---
        quantiles_all = torch.cat([quantiles_vac, quantiles_ws], dim=2)
        N_cand_total = K_cand + W

        # --- CVaR per head: sort quantiles, average lowest alpha fraction ---
        cvar_per_head = self._compute_cvar_per_head(quantiles_all)
        # (K_heads, B, N_cand_total)

        cvar_mean = cvar_per_head.mean(dim=0)  # (B, N_cand_total)
        cvar_std = cvar_per_head.std(dim=0)    # (B, N_cand_total)

        # --- Epistemic uncertainty on CVaR (CV) ---
        c_stab = 1.0
        u_ep_cvar = cvar_std / (cvar_mean.abs() + c_stab)  # (B, N_cand_total)

        # --- Action mask and heuristic in local space ---
        global_mask = batch["global"]["action_mask"].to(device).bool()
        global_heur = batch["global"]["heuristic_scores"].to(device)

        local_mask_vac = global_mask.gather(1, aux["selected_idx"])
        local_mask_ws = global_mask[:, self.n_vacancies:]
        local_mask = torch.cat([local_mask_vac, local_mask_ws], dim=1)

        local_heur_vac = global_heur.gather(1, aux["selected_idx"])
        local_heur_ws = global_heur[:, self.n_vacancies:]
        local_heur = torch.cat([local_heur_vac, local_heur_ws], dim=1)

        # --- LCB-CVaR reference selection ---
        lcb_cvar = cvar_mean - self.reference_lcb_beta * cvar_std
        lcb_eval = (lcb_cvar + local_heur).masked_fill(~local_mask, float('-inf'))
        a_star = lcb_eval.argmax(dim=1)  # (B,)

        # --- Build soft mask: start with all 1.0 (keep) ---
        soft_mask_local = torch.ones(B, N_cand_total, device=device)

        for b in range(B):
            a_best = a_star[b].item()
            u_best = u_ep_cvar[b, a_best].item()

            for a_i in range(N_cand_total):
                if a_i == a_best:
                    continue  # never suppress the reference action
                if not local_mask[b, a_i]:
                    continue  # skip illegal actions

                # Gate: Epistemic confidence on CVaR
                if max(u_best, u_ep_cvar[b, a_i].item()) > self.tau_ep:
                    continue  # uncertain → keep

                # CVaR discrepancy test across ensemble members
                cvar_ref = cvar_per_head[:, b, a_best]  # (K_heads,)
                cvar_a = cvar_per_head[:, b, a_i]       # (K_heads,)
                d_m = (cvar_ref - cvar_a).abs()          # (K_heads,)

                q_val = torch.quantile(
                    d_m.float(), q=self.ensemble_quantile_q
                ).item()

                if q_val <= self.epsilon_rho:
                    soft_mask_local[b, a_i] = self.eta  # soft suppress

        # --- Scatter back to full action space ---
        full_soft_mask = torch.ones(
            B, self.n_vacancies + self.n_workstations,
            device=device,
        )
        # Vacancy candidates
        full_soft_mask.scatter_(1, aux["selected_idx"], soft_mask_local[:, :K_cand])
        # Workstation candidates
        full_soft_mask[:, self.n_vacancies:] = soft_mask_local[:, K_cand:]

        return full_soft_mask

    @torch.no_grad()
    def compute_uncertainty_stats(self, batch) -> dict:
        """
        Compute uncertainty diagnostics for monitoring (no gradient).

        Returns dict with:
          - u_ep_{mean,median,max,p90,p99}: epistemic uncertainty (CV on mean-Q)
          - w1_mean, w1_max: W1 distance between greedy and other actions
          - mask_rate: fraction of actions pruned by DAET
          - ec_roaa_mask_rate: fraction of actions suppressed by EC-ROAA
          - cvar_discrepancy_mean: mean CVaR discrepancy from LCB-CVaR ref
          - u_ep_cvar_mean: mean epistemic uncertainty on CVaR
        """
        quantiles_vac, quantiles_ws, aux = self._get_ensemble_quantiles(batch)
        B = aux["B"]
        K_cand = aux["K"]
        W = aux["W"]
        device = quantiles_vac.device

        # --- Combine vac + ws quantiles ---
        quantiles_all = torch.cat([quantiles_vac, quantiles_ws], dim=2)
        N_cand_total = K_cand + W

        # --- Q-values per head ---
        q_per_head = quantiles_all.mean(dim=3)  # (K_heads, B, N_cand_total)
        q_mean = q_per_head.mean(dim=0)         # (B, N_cand_total)
        q_std = q_per_head.std(dim=0)           # (B, N_cand_total)

        # --- Epistemic uncertainty (CV) ---
        c_stab = 1.0
        u_ep = q_std / (q_mean.abs() + c_stab)  # (B, N_cand_total)

        # --- Apply action mask to find valid greedy action ---
        global_mask = batch["global"]["action_mask"].to(device).bool()
        global_heur = batch["global"]["heuristic_scores"].to(device)
        local_mask_vac = global_mask.gather(1, aux["selected_idx"])
        local_mask_ws = global_mask[:, self.n_vacancies:]
        local_mask = torch.cat([local_mask_vac, local_mask_ws], dim=1)
        local_heur_vac = global_heur.gather(1, aux["selected_idx"])
        local_heur_ws = global_heur[:, self.n_vacancies:]
        local_heur = torch.cat([local_heur_vac, local_heur_ws], dim=1)

        q_mean_eval = q_mean + local_heur
        q_mean_eval = q_mean_eval.masked_fill(~local_mask, float('-inf'))
        a_star = q_mean_eval.argmax(dim=1)  # (B,)

        # --- W1 distances from greedy to all others ---
        w1_all = []
        for b in range(B):
            a_best = a_star[b].item()
            q_best = quantiles_all[:, b, a_best, :]  # (K_heads, N_q)
            for a_i in range(N_cand_total):
                if a_i == a_best or not local_mask[b, a_i]:
                    continue
                q_i = quantiles_all[:, b, a_i, :]  # (K_heads, N_q)
                w1 = (q_best - q_i).abs().mean(dim=1).mean().item()
                w1_all.append(w1)

        # --- Epistemic stats (only over valid actions) ---
        u_valid = u_ep[local_mask].cpu().numpy()
        stats = {}
        if len(u_valid) > 0:
            stats["u_ep_mean"] = float(np.mean(u_valid))
            stats["u_ep_median"] = float(np.median(u_valid))
            stats["u_ep_max"] = float(np.max(u_valid))
            stats["u_ep_p90"] = float(np.percentile(u_valid, 90))
            stats["u_ep_p99"] = float(np.percentile(u_valid, 99))
        else:
            stats["u_ep_mean"] = 0.0
            stats["u_ep_median"] = 0.0
            stats["u_ep_max"] = 0.0
            stats["u_ep_p90"] = 0.0
            stats["u_ep_p99"] = 0.0

        if len(w1_all) > 0:
            stats["w1_mean"] = float(np.mean(w1_all))
            stats["w1_max"] = float(np.max(w1_all))
        else:
            stats["w1_mean"] = 0.0
            stats["w1_max"] = 0.0

        # --- DAET mask rate ---
        daet_mask = self.compute_daet_mask(
            batch, quantiles_vac=quantiles_vac,
            quantiles_ws=quantiles_ws, aux=aux,
        )
        total_valid = local_mask.sum().item()
        kept = (daet_mask.gather(1, aux["selected_idx"]).bool() & local_mask_vac).sum().item()
        kept += (daet_mask[:, self.n_vacancies:].bool() & local_mask_ws).sum().item()
        stats["mask_rate"] = 1.0 - kept / max(total_valid, 1)

        # --- EC-ROAA metrics ---
        cvar_per_head = self._compute_cvar_per_head(quantiles_all)
        cvar_mean = cvar_per_head.mean(dim=0)  # (B, N_cand_total)
        cvar_std = cvar_per_head.std(dim=0)

        # Epistemic uncertainty on CVaR
        u_ep_cvar = cvar_std / (cvar_mean.abs() + c_stab)
        u_cvar_valid = u_ep_cvar[local_mask].cpu().numpy()
        stats["u_ep_cvar_mean"] = float(np.mean(u_cvar_valid)) if len(u_cvar_valid) > 0 else 0.0

        # LCB-CVaR reference
        lcb_cvar = cvar_mean - self.reference_lcb_beta * cvar_std
        lcb_eval = (lcb_cvar + local_heur).masked_fill(~local_mask, float('-inf'))
        a_star_cvar = lcb_eval.argmax(dim=1)  # (B,)

        # CVaR discrepancy from EC-ROAA reference
        cvar_disc_all = []
        for b in range(B):
            a_best_c = a_star_cvar[b].item()
            cvar_ref_heads = cvar_per_head[:, b, a_best_c]  # (K_heads,)
            for a_i in range(N_cand_total):
                if a_i == a_best_c or not local_mask[b, a_i]:
                    continue
                d_m = (cvar_ref_heads - cvar_per_head[:, b, a_i]).abs()
                cvar_disc_all.append(d_m.mean().item())

        stats["cvar_discrepancy_mean"] = float(np.mean(cvar_disc_all)) if cvar_disc_all else 0.0
        stats["cvar_discrepancy_max"] = float(np.max(cvar_disc_all)) if cvar_disc_all else 0.0

        # EC-ROAA soft mask rate
        ec_roaa_mask = self.compute_ec_roaa_mask(
            batch, quantiles_vac=quantiles_vac,
            quantiles_ws=quantiles_ws, aux=aux,
        )
        # Count actions suppressed (eta < 1.0) among valid actions
        ec_local_vac = ec_roaa_mask.gather(1, aux["selected_idx"])
        ec_local_ws = ec_roaa_mask[:, self.n_vacancies:]
        suppressed_vac = ((ec_local_vac < 1.0) & local_mask_vac).sum().item()
        suppressed_ws = ((ec_local_ws < 1.0) & local_mask_ws).sum().item()
        stats["ec_roaa_mask_rate"] = (suppressed_vac + suppressed_ws) / max(total_valid, 1)

        return stats

    def get_action_with_daet(self, batch, action=None):
        """
        Action selection with DAET-Mask pruning applied.

        Returns the same interface as get_action_and_value but with
        pruned actions masked out before sampling.
        """
        quantiles_vac, quantiles_ws, aux = self._get_ensemble_quantiles(batch)
        logits = self._quantiles_to_logits(quantiles_vac, quantiles_ws, aux, batch)

        # Apply DAET mask on top of existing action mask.
        daet_mask = self.compute_daet_mask(batch)
        logits = logits.masked_fill(~daet_mask, self.neg_inf.to(logits.dtype))

        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()

        device = logits.device
        value_feat = torch.cat([
            batch["global"]["num_orders_rest"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_soft_orders"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_requests"].to(device).unsqueeze(-1),
        ], dim=-1)
        value = self.value_head(value_feat)

        return action, probs.log_prob(action), probs.entropy(), value
