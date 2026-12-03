import pdb

import torch
import torch.nn as nn
from line_profiler import profile
from torch.distributions.categorical import Categorical
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv, HeteroConv

from algorithms.models import MLP
from common_args import env_attr
from utils import load_layout


class HetGAT(nn.Module):
    """
    Batched PyG HetGAT 编码器（vacancy 仍作为动作节点）：
    - 每个样本一张异构图：{stage, rob, vac(selected K), ws}
    - vac->ws 全连接（以及反向）
    - 使用 Batch.from_data_list 一次前向处理 B 张图
    - 输出 logits: [B, n_vacancies + n_workstations]
    """
    def __init__(self, model_config: dict):
        super().__init__()
        self.model_config = model_config
        layout = load_layout(self.model_config.get("layout"))

        self.n_robots = len(layout["robots"])
        if self.model_config.get("n_robots"):
            self.n_robots = int(self.model_config["n_robots"])
        self.n_workstations = len(layout["workstations"])
        self.n_shelves = len(layout["shelves"])
        self.n_vacancies = self.n_shelves

        self.device = self.model_config.get("device", "cpu")
        self.embed_dim = int(self.model_config.get("embed_dim", 256))
        self.soft_allocate = bool(self.model_config.get("soft_allocate", True))
        self.multi_head = bool(self.model_config.get("multi_head", False))

        self.num_layers = int(self.model_config.get("num_layers", 3))
        self.heads = int(self.model_config.get("nhead", 4))
        self.dropout = float(self.model_config.get("dropout", 0.0))

        # ---- embeddings ----
        self.robot_state_emb = nn.Embedding(env_attr.n_robot_state, self.embed_dim)
        self.vacancy_state_emb = nn.Embedding(4, self.embed_dim)  # occupied / will_pick / will_return / empty
        self.stage_emb = nn.Embedding(env_attr.n_robot_state, self.embed_dim)

        # ---- node encoders (保持与现有 obs 口径接近) ----
        if self.soft_allocate:
            self.rob_mlp = MLP(5, self.embed_dim)  # [x,y,num_req,v,soft_cnt]
            self.vac_mlp = MLP(6, self.embed_dim)  # [x,y,dist,num_req,v,soft_cnt]
            self.ws_mlp  = MLP(7, self.embed_dim)  # [x,y,dist,num_req,cost,load,v]
        else:
            self.rob_mlp = MLP(3, self.embed_dim)  # [x,y,num_req]
            self.vac_mlp = MLP(4, self.embed_dim)  # [x,y,dist,num_req]
            self.ws_mlp  = MLP(6, self.embed_dim)  # [x,y,dist,num_req,cost,load]

        # ---- HetGAT layers ----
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

                    ("rob", "to", "vac"):   gat(edge_dim=1),  # dist
                    ("rob", "to", "ws"):    gat(edge_dim=1),  # dist
                    ("vac", "rev_to", "rob"): gat(edge_dim=1),
                    ("ws",  "rev_to", "rob"): gat(edge_dim=1),

                    # 两种情况都只用 dist
                    ("vac", "to", "ws"):      gat(edge_dim=1),
                    ("ws",  "rev_to", "vac"): gat(edge_dim=1),
                },
                aggr="sum",
            ))
            self.norms.append(nn.ModuleDict({
                "rob": nn.LayerNorm(self.embed_dim),
                "vac": nn.LayerNorm(self.embed_dim),
                "ws": nn.LayerNorm(self.embed_dim),
                "stage": nn.LayerNorm(self.embed_dim),
            }))

        # ---- scoring head ----
        self.score = nn.Sequential(
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 1),
        )
        self.value_head = nn.Linear(3, 1)
        self.register_buffer("neg_inf", torch.tensor(-1e9, dtype=torch.float32))

    def _vac_state_id(self, vac_state_raw: torch.Tensor) -> torch.Tensor:
        """
        vacancy.state 映射到 0..3:
        - 0: occupied (state < n_shelves)
        - 1: will_pick (n_shelves <= state < 2*n_shelves)
        - 2: will_return (2*n_shelves <= state < 3*n_shelves)
        - 3: empty (== 3*n_shelves)
        """
        s = vac_state_raw
        out = torch.full_like(s, 3)
        out = torch.where(s < self.n_shelves, torch.zeros_like(out), out)
        out = torch.where((s >= self.n_shelves) & (s < 2 * self.n_shelves), torch.ones_like(out), out)
        out = torch.where((s >= 2 * self.n_shelves) & (s < 3 * self.n_shelves), torch.full_like(out, 2), out)
        return out.clamp_(0, 3)

    def _score_pair(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        q: [B,D], k: [B,N,D] -> [B,N]
        """
        B, N, D = k.shape
        q2 = q.unsqueeze(1).expand(-1, N, -1)
        return self.score(torch.cat([q2, k], dim=-1)).squeeze(-1)

    @profile
    def _build_batched_graph_vectorized(self, batch, K: int):
        """
        向量化构建 Batch 图，移除 Python 循环。
        关键修改：建立 All Robots <-> Vacancies 的连接，以引入多智能体协作信息。
        """
        device = self.device
        robots = batch["robots"]
        ws = batch["workstations"]
        shelves = batch["shelves"]
        vacancies = batch["vacancies"]
        glob = batch["global"]
        
        K = max(1, K) # 修复 K=0 问题

        B = robots["state"].size(0)
        R = self.n_robots
        W = self.n_workstations

        # =========================================================
        # 1. 准备节点特征 (Flatten [B, N, F] -> [B*N, F])
        # (这部分逻辑保持不变)
        # =========================================================

        # --- Vacancy Nodes [B, K] ---
        raw_sel_idx = glob["selected_idx"].long().to(device)
        if raw_sel_idx.size(1) < K:
            padding = torch.zeros((B, K - raw_sel_idx.size(1)), dtype=torch.long, device=device)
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
        vac_dist  = gather_bk(vacancies["distance"].to(device), selected_idx).unsqueeze(-1) 
        
        shelf_idx = vac_state.clamp_max(self.n_shelves) 
        vac_numreq = gather_bk(shelves["num_requests"].to(device), shelf_idx).unsqueeze(-1)

        vac_feat = torch.cat([vac_coord, vac_dist, vac_numreq], dim=-1)
        if self.soft_allocate:
            vac_v = gather_bk(shelves["v"].to(device), shelf_idx).unsqueeze(-1)
            vac_soft = gather_bk(shelves["soft_orders_cnt"].to(device), shelf_idx).unsqueeze(-1)
            vac_feat = torch.cat([vac_feat, vac_v, vac_soft], dim=-1)

        vac_x = self.vac_mlp(vac_feat.view(B*K, -1)) + \
                self.vacancy_state_emb(self._vac_state_id(vac_state.view(B*K)))

        # --- WS Nodes [B, W] ---
        ws_coord = ws["coord"].to(device)
        ws_dist = ws["distance"].to(device).unsqueeze(-1)
        ws_numreq = ws["num_requests"].to(device).unsqueeze(-1)
        ws_cost = ws["cost"].to(device).unsqueeze(-1)
        ws_load = ws["load"].to(device).unsqueeze(-1)
        
        ws_feat = torch.cat([ws_coord, ws_dist, ws_numreq, ws_cost, ws_load], dim=-1)
        if self.soft_allocate:
            ws_v = ws["v"].to(device).unsqueeze(-1)
            ws_feat = torch.cat([ws_feat, ws_v], dim=-1)
        
        ws_x = self.ws_mlp(ws_feat.view(B*W, -1))

        # --- Robot Nodes [B, R] ---
        rob_coord = robots["coord"].to(device)
        rob_state = robots["state"].to(device)
        rob_shelf = robots["shelf"].to(device).clamp_max(self.n_shelves)
        
        rob_numreq = gather_bk(shelves["num_requests"].to(device), rob_shelf).unsqueeze(-1)
        rob_feat = torch.cat([rob_coord, rob_numreq], dim=-1)
        if self.soft_allocate:
            rob_v = gather_bk(shelves["v"].to(device), rob_shelf).unsqueeze(-1)
            rob_soft = gather_bk(shelves["soft_orders_cnt"].to(device), rob_shelf).unsqueeze(-1)
            rob_feat = torch.cat([rob_feat, rob_v, rob_soft], dim=-1)
            
        rob_x = self.rob_mlp(rob_feat.view(B*R, -1)) + \
                self.robot_state_emb(rob_state.view(B*R))

        # --- Stage Nodes [B, 1] ---
        next_robot = glob["next_robot"].long().to(device) 
        next_state = rob_state.gather(1, next_robot.unsqueeze(1)).squeeze(1) 
        stage_x = self.stage_emb(next_state)

        # =========================================================
        # 2. 构建大图 HeteroData
        # =========================================================
        data = HeteroData()
        data["vac"].x = vac_x
        data["ws"].x = ws_x
        data["rob"].x = rob_x
        data["stage"].x = stage_x
        
        # =========================================================
        # 3. 向量化构建边索引
        # =========================================================
        
        batch_ids = torch.arange(B, device=device)
        
        # --- Pattern 1: Stage -> All (保持不变，广播全局信息) ---
        stage_src = batch_ids.repeat_interleave(K) # [B*K]
        stage_dst_vac = torch.arange(B * K, device=device) 
        data[("stage", "to", "vac")].edge_index = torch.stack([stage_src, stage_dst_vac], dim=0)
        
        stage_src_ws = batch_ids.repeat_interleave(W) 
        stage_dst_ws = torch.arange(B * W, device=device)
        data[("stage", "to", "ws")].edge_index = torch.stack([stage_src_ws, stage_dst_ws], dim=0)
        
        stage_src_r = batch_ids.repeat_interleave(R)
        stage_dst_r = torch.arange(B * R, device=device)
        data[("stage", "to", "rob")].edge_index = torch.stack([stage_src_r, stage_dst_r], dim=0)

        # !!! CRITICAL CHANGE !!!
        # --- Pattern 2: All Robots <-> Vacancies (Many-to-Many) ---
        # 之前只连接了 next_robot，导致丢失其他机器人信息。
        # 现在连接所有机器人，边权为距离。
        
        # 生成 B 个 R x K 的全连接索引
        r_idx = torch.arange(R, device=device)
        k_idx = torch.arange(K, device=device)
        grid_r, grid_k = torch.meshgrid(r_idx, k_idx, indexing='ij') # [R, K]
        
        base_src_r = grid_r.flatten() # [R*K]
        base_dst_vac = grid_k.flatten() # [R*K]
        
        num_edges_rv = R * K
        block_idx = torch.arange(B, device=device).view(-1, 1)
        
        src_offsets_r = (block_idx * R).flatten().repeat_interleave(num_edges_rv)
        dst_offsets_vac = (block_idx * K).flatten().repeat_interleave(num_edges_rv)
        
        full_src_r = base_src_r.repeat(B) + src_offsets_r
        full_dst_vac = base_dst_vac.repeat(B) + dst_offsets_vac
        
        data[("rob", "to", "vac")].edge_index = torch.stack([full_src_r, full_dst_vac], dim=0)
        data[("vac", "rev_to", "rob")].edge_index = torch.stack([full_dst_vac, full_src_r], dim=0)
        
        # Edge Attr: Distance between Rob and Vac
        # rob_coord: [B, R, 2], vac_coord: [B, K, 2]
        # Diff: [B, R, 1, 2] - [B, 1, K, 2] -> [B, R, K, 2]
        drv = (rob_coord.unsqueeze(2) - vac_coord.unsqueeze(1)).abs().sum(dim=-1) # [B, R, K]
        drv_flat = drv.view(-1, 1)
        
        data[("rob", "to", "vac")].edge_attr = drv_flat
        data[("vac", "rev_to", "rob")].edge_attr = drv_flat

        # --- Pattern 3: All Robots <-> Workstations (Many-to-Many) ---
        # 同样改为全连接
        
        w_idx = torch.arange(W, device=device)
        grid_r_w, grid_w_r = torch.meshgrid(r_idx, w_idx, indexing='ij')
        base_src_r_w = grid_r_w.flatten() # [R*W]
        base_dst_w = grid_w_r.flatten()   # [R*W]
        
        num_edges_rw = R * W
        src_offsets_r_w = (block_idx * R).flatten().repeat_interleave(num_edges_rw)
        dst_offsets_w = (block_idx * W).flatten().repeat_interleave(num_edges_rw)
        
        full_src_r_w = base_src_r_w.repeat(B) + src_offsets_r_w
        full_dst_w = base_dst_w.repeat(B) + dst_offsets_w
        
        data[("rob", "to", "ws")].edge_index = torch.stack([full_src_r_w, full_dst_w], dim=0)
        data[("ws", "rev_to", "rob")].edge_index = torch.stack([full_dst_w, full_src_r_w], dim=0)

        # Distance Rob <-> WS
        drw = (rob_coord.unsqueeze(2) - ws_coord.unsqueeze(1)).abs().sum(dim=-1) # [B, R, W]
        drw_flat = drw.view(-1, 1)
        
        data[("rob", "to", "ws")].edge_attr = drw_flat
        data[("ws", "rev_to", "rob")].edge_attr = drw_flat

        # --- Pattern 4: Vac <-> Ws (保持原来的全连接) ---
        grid_k_w, grid_w_k = torch.meshgrid(k_idx, w_idx, indexing='ij') 
        base_src_v = grid_k_w.flatten() 
        base_dst_w_v = grid_w_k.flatten()
        
        num_edges_vw = K * W
        src_offsets_v = (block_idx * K).flatten().repeat_interleave(num_edges_vw)
        dst_offsets_w_v = (block_idx * W).flatten().repeat_interleave(num_edges_vw)
        
        full_src_v = base_src_v.repeat(B) + src_offsets_v
        full_dst_w_v = base_dst_w_v.repeat(B) + dst_offsets_w_v
        
        data[("vac", "to", "ws")].edge_index = torch.stack([full_src_v, full_dst_w_v], dim=0)
        data[("ws", "rev_to", "vac")].edge_index = torch.stack([full_dst_w_v, full_src_v], dim=0)
        
        dvw = (vac_coord.unsqueeze(2) - ws_coord.unsqueeze(1)).abs().sum(dim=-1) # [B, K, W]
        dvw_flat = dvw.view(-1, 1)
        
        data[("vac", "to", "ws")].edge_attr = dvw_flat
        data[("ws", "rev_to", "vac")].edge_attr = dvw_flat

        aux = {
            "selected_idx": selected_idx, 
            "next_robot": next_robot,
            "next_state": next_state,
            "B": B, "K": K, "W": W, "R": R
        }
        
        return data, aux

    @profile
    def _get_logits(self, batch):
        device = self.device
        
        # 假设 batch["global"]["len"] 是 [B]，我们取 max
        lengths = batch["global"]["len"].to(device)
        # 修复：即使 max 为 0，也要传入 K=1 给 build_graph 防止报错
        if lengths.numel() == 0: # 极其罕见
             K = 1
        else:
             K = int(lengths.max().item())
             if K == 0: 
                 K = 1

        # 1. 向量化构建大图 (No Python Loop!)
        g, aux = self._build_batched_graph_vectorized(batch, K=K)
        
        # 收集 edge_attr
        edge_attr_dict = {}
        for et in g.edge_types:
            store = g[et]
            if hasattr(store, "edge_attr") and store.edge_attr is not None:
                edge_attr_dict[et] = store.edge_attr

        # 2. Forward
        x_dict = g.x_dict
        for li, conv in enumerate(self.convs):
            x_new = conv(x_dict, g.edge_index_dict, edge_attr_dict=edge_attr_dict)

            # residual + norm with identity fallback
            x_out = {}
            for nt, x_old in x_dict.items():
                if nt in x_new and x_new[nt] is not None:
                    x_out[nt] = self.norms[li][nt](x_new[nt] + x_old)
                else:
                    x_out[nt] = x_old
            x_dict = x_out

        # 3. Reshape Back
        B, K, W, R = aux["B"], aux["K"], aux["W"], aux["R"]
        D = self.embed_dim

        h_rob = x_dict["rob"].view(B, R, D)
        h_ws  = x_dict["ws"].view(B, W, D)
        h_vac = x_dict["vac"].view(B, K, D)

        next_robot = aux["next_robot"]  # [B]
        q = h_rob[torch.arange(B, device=device), next_robot]  # [B,D]

        vac_logits_small = self._score_pair(q, h_vac)  # [B,K]
        ws_logits = self._score_pair(q, h_ws)          # [B,W]

        # 4. Scatter Full
        full = torch.full((B, self.n_vacancies + self.n_workstations), self.neg_inf.item(), device=device, dtype=vac_logits_small.dtype)
        # aux["selected_idx"] is [B, K]
        full.scatter_(1, aux["selected_idx"], vac_logits_small)
        full[:, self.n_vacancies:] = ws_logits
        full = full + batch["global"]["heuristic_scores"].to(device)

        if "action_mask" in batch["global"]:
            mask = batch["global"]["action_mask"].to(device).bool()
            full = full.masked_fill(~mask, self.neg_inf.to(full.dtype))

        return full

    def get_action_and_value(self, batch, action=None):
        device = self.device
        logits = self._get_logits(batch)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()

        value_feat = torch.cat([
            batch["global"]["num_orders_rest"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_soft_orders"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_requests"].to(device).unsqueeze(-1),
        ], dim=-1)
        value = self.value_head(value_feat)
        return action, probs.log_prob(action), probs.entropy(), value

    def get_logits(self, batch):
        return self._get_logits(batch)

    def get_value(self, batch, **kwargs):
        device = self.device
        value_feat = torch.cat([
            batch["global"]["num_orders_rest"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_soft_orders"].to(device).unsqueeze(-1),
            batch["global"]["num_completed_requests"].to(device).unsqueeze(-1),
        ], dim=-1)
        return self.value_head(value_feat)