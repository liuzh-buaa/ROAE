import pdb

import torch
import torch.nn as nn
from line_profiler import profile
from torch.distributions.categorical import Categorical

from algorithms.models import MLP, AttentionLogitsHead
from common_args import RobotState, env_attr
from utils import load_layout


class RequestTransformer(nn.Module):
    def __init__(self, model_config: dict):
        super().__init__()
        self.model_config = model_config
        layout_path = self.model_config.get('layout')
        layout = load_layout(layout_path)
        self.n_robots = len(layout['robots'])
        if self.model_config['n_robots']:
            self.n_robots = self.model_config['n_robots']
        self.n_workstations = len(layout['workstations'])
        self.n_shelves = len(layout['shelves'])
        self.n_vacancies = self.n_shelves
        self.x_max = layout['x_max']
        self.y_max = layout['y_max']
        self.device = self.model_config.get('device')
        embed_dim = self.model_config.get('embed_dim', 512)
        self.num_phases = 3
        self.phase_embedding = nn.Embedding(env_attr.n_robot_state, embed_dim)
        self.robot_state_embedding = nn.Embedding(env_attr.n_robot_state, embed_dim)
        self.vacancy_state_embedding = nn.Embedding(2, embed_dim)
        self.multi_head = self.model_config.get('multi_head', False)
        self.proj = self.model_config.get('proj', True)
        self.soft_allocate = self.model_config.get('soft_allocate', True)
        self.n_vacancies_emb = self.n_vacancies
        self.training = True
        self.use_bias = self.model_config.get('use_bias', False)
        self.embed_dim = embed_dim
        if self.soft_allocate:
            self.decision_robot_mlp = MLP(5, embed_dim) # [x, y, num_req, v, soft_cnt]
            self.robot_mlp = MLP(5, embed_dim) # [x, y, num_req, v, soft_cnt]
            self.vacancy_mlp = MLP(6, embed_dim) # [x, y, dis, num_req, v, soft_cnt]
            self.ws_mlp = MLP(7, embed_dim)
        else:
            self.decision_robot_mlp = MLP(3, embed_dim) # [x, y, num_req]
            self.robot_mlp = MLP(3, embed_dim) # [x, y, num_req]
            self.vacancy_mlp = MLP(4, embed_dim) # [x, y, dis, num_req]
            self.ws_mlp = MLP(6, embed_dim) # [x, y, dis, match, num_req, cost]
        # 6) Transformer Encoder: 接收实体序列长度 L, 每个 embedding 大小 embed_dim
        nhead = self.model_config.get('nhead', 8)
        num_layers = self.model_config.get('num_layers', 6)
        ff_dim = embed_dim * nhead
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, dim_feedforward=ff_dim, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.vacancy_gate = nn.Sequential(nn.Linear(embed_dim * 2, 1), nn.Sigmoid())
        self.robot_gate = nn.Sequential(nn.Linear(embed_dim * 2, 1), nn.Sigmoid())
        if self.use_bias:
            self.alpha = nn.Parameter(torch.ones(1))
            self.phase_attn = nn.Parameter(torch.ones(1))
            self.vacancy_workstation_mlp = nn.Sequential(
                nn.Linear(2, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, nhead)
            )
            self.robot_workstation_mlp = nn.Sequential(
                nn.Linear(2, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, nhead)
            )
            self.dist_bias_mlp = nn.Sequential(
                nn.Linear(1, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, nhead)
            )
        if self.multi_head:
            self.policy_head = nn.ModuleList()
            for i in range(self.num_phases):
                self.policy_head.append(AttentionLogitsHead(embed_dim, self.proj))
        else:
            self.policy_head = nn.Linear(embed_dim, 1)
        self.value_head = nn.Linear(3, 1)
        N = self.n_robots
        keep_pos_map = []
        base = torch.arange(N - 1)
        for skip in range(N):
            kp = base + (base >= skip).long()
            keep_pos_map.append(kp)
        self.register_buffer('keep_pos_map', torch.stack(keep_pos_map, dim=0))  # shape (N, N-1)
        # 预创建常量/尾部 entity 序列，避免在推理里重复创建
        self.register_buffer('neg_inf', torch.tensor(-1e9, dtype=torch.float32))

    # @profile
    def _encode_entities(self, batch):
        """
        将各实体编码到同一 embedding 空间，输出各 [B, embed_dim]
        """
        B = batch['robots']['state'].shape[0]
        robots = batch['robots']
        shelves = batch['shelves']
        vacancies = batch['vacancies']
        ws = batch['workstations']
        idx2 = batch['global']['next_robot']
        next_robot_state = robots['state'].gather(1, idx2.unsqueeze(1)).squeeze(1)
        next_robot_coord = robots['coord'].gather(1, idx2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, robots['coord'].size(-1))).squeeze(1)
        next_robot_shelf = robots['shelf'].gather(1, idx2.unsqueeze(1)).squeeze(1)
        phase_emb = self.phase_embedding(next_robot_state).unsqueeze(1)  # [B, 1, embed_dim]
        
        batch_indices = torch.arange(B, device=self.device).unsqueeze(1)
        shelf_indices = vacancies['state'].clamp_max(self.n_shelves)
        feat_s = torch.cat([
            vacancies['distance'].unsqueeze(-1),      
            vacancies['coord'],
            shelves['num_requests'][batch_indices, shelf_indices].unsqueeze(-1)
        ], dim=-1)                # [B, N_s, shelf_feat_dim]
        if self.soft_allocate:
            feat_s = torch.cat([
                feat_s, 
                shelves['v'][batch_indices, shelf_indices].unsqueeze(-1),
                shelves['soft_orders_cnt'][batch_indices, shelf_indices].unsqueeze(-1)
            ], dim=-1)  # [B, N_s, shelf_feat_dim + 1]
        vacancy_state = (vacancies['state'] < self.n_shelves).long()
        vacancy_emb_1 = self.vacancy_mlp(feat_s)
        vacancy_emb_2 = self.vacancy_state_embedding(vacancy_state)
        vacancy_emb = vacancy_emb_1 + vacancy_emb_2      # [B, N_s, embed_dim]
        
        keep_pos = self.keep_pos_map[idx2]  # shape (B, N-1)

        # gather instead of mask + masked_select
        rest_robot_shelf = robots['shelf'].gather(1, keep_pos)            # [B, N-1]
        rest_robot_coord = robots['coord'].gather(1, keep_pos.unsqueeze(-1).expand(-1, -1, robots['coord'].size(-1)))  # [B, N-1, 2]
        rest_robot_state = robots['state'].gather(1, keep_pos)            # [B, N-1]

        robot_state = torch.cat([next_robot_state.unsqueeze(1), rest_robot_state], dim=1)

        # 首位（next_robot）使用 decision_robot_mlp，其余使用 robot_mlp
        # feat_r: [B, N, feat_dim]
        # 使用显式的 batch 行索引，避免广播导致的维度错位
        batch_idx = torch.arange(B, device=self.device)              # shape [B]
        # next robot 的 num_requests -> [B,1,1]
        nr_numreq = shelves['num_requests'][batch_idx, next_robot_shelf].unsqueeze(1).unsqueeze(-1)
        # rest robots 的 num_requests -> [B, N-1, 1]
        rest_numreq = shelves['num_requests'][batch_idx.unsqueeze(1), rest_robot_shelf].unsqueeze(-1)
        feat_first = torch.cat([next_robot_coord.unsqueeze(1), nr_numreq], dim=-1)               # [B,1,feat]
        feat_rest = torch.cat([rest_robot_coord, rest_numreq], dim=-1)                          # [B,N-1,feat]
        if self.soft_allocate:
            nr_v = torch.cat([
                shelves['v'][batch_idx, next_robot_shelf].unsqueeze(1).unsqueeze(-1),
                shelves['soft_orders_cnt'][batch_idx, next_robot_shelf].unsqueeze(1).unsqueeze(-1)
            ], dim=-1)  # [B,1,2]
            rest_v = torch.cat([
                shelves['v'][batch_idx.unsqueeze(1), rest_robot_shelf].unsqueeze(-1),
                shelves['soft_orders_cnt'][batch_idx.unsqueeze(1), rest_robot_shelf].unsqueeze(-1)
            ], dim=-1)  # [B,N-1,2]
            feat_first = torch.cat([feat_first, nr_v], dim=-1)  # [B,1,feat+2]
            feat_rest = torch.cat([feat_rest, rest_v], dim=-1)  # [B,N-1,feat+2]
        emb_first = self.decision_robot_mlp(feat_first)  # [B,1,D]
        emb_rest = self.robot_mlp(feat_rest)             # [B,N-1,D]
        robot_emb_1 = torch.cat([emb_first, emb_rest], dim=1)  # [B,N,D]
        robot_emb_2 = self.robot_state_embedding(robot_state)
        robot_emb = robot_emb_1 + robot_emb_2
        
        feat_ws = torch.cat([
            ws['distance'].unsqueeze(-1),
            ws['coord'],
            # ws['match'].unsqueeze(-1),
            ws['num_requests'].unsqueeze(-1),
            ws['cost'].unsqueeze(-1),
            ws['load'].unsqueeze(-1),
        ], dim=-1) # [B, N_ws, ws_feat_dim]
        if self.soft_allocate:
            feat_ws = torch.cat([feat_ws, ws['v'].unsqueeze(-1)], dim=-1)  # [B, N_ws, ws_feat_dim + 1]
        ws_emb = self.ws_mlp(feat_ws)
        return phase_emb, robot_emb, vacancy_emb, ws_emb

    def _make_seq(self, vacancy_emb, ws_emb, robot_emb, phase_emb):
        """统一构造序列：vacancy, workstation, robot, phase（若传入 None 则跳过）。"""
        seq_list = []
        seq_list.append(vacancy_emb)
        seq_list.append(ws_emb)
        seq_list.append(robot_emb)
        seq_list.append(phase_emb)
        return torch.cat(seq_list, dim=1)

    def _prepare_enc(self, batch):
        """
        统一处理 selected 子集 / 全量两种情况：
        返回 (enc, seq, n_vacancies_in_enc, selected_idx_or_None, batch_used_for_encoding)
        enc 已截断到 vacancy + workstations + decision 部分（与原逻辑一致）。
        """
        device = self.device
        sel_info = batch.get('global', {})
        # helper：在 dim=1 上按每样本索引选取（支持 2D 和 3D 张量）
        def batch_gather(tensor, idx):
            if tensor.dim() == 2:
                return torch.gather(tensor, 1, idx)
            else:
                B_, K = idx.size()
                feat = tensor.size(-1)
                idx_expand = idx.unsqueeze(-1).expand(-1, -1, feat)
                return torch.gather(tensor, 1, idx_expand)

        lengths = sel_info['len'].to(device)  # [B]
        n_selected_vacancies = int(lengths.max().item())
        selected_idx = sel_info['selected_idx'][:, :n_selected_vacancies].long().to(device)  # [B, K]

        # 构造临时 batch（不修改原 batch）
        vacancies = batch['vacancies']
        selected_vacancies = {}
        for key, tensor in vacancies.items():
            selected_vacancies[key] = batch_gather(tensor.to(device), selected_idx)
        batch_sel = dict(batch)
        batch_sel['vacancies'] = selected_vacancies

        # encode
        phase_emb, robot_emb, vacancy_emb, ws_emb = self._encode_entities(batch_sel)
        seq = self._make_seq(vacancy_emb, ws_emb, robot_emb, phase_emb)

        # transformer 调用（与原逻辑一致）
        B = seq.shape[0]
        K = n_selected_vacancies
        vac_mask = (torch.arange(K, device=device).unsqueeze(0).expand(B, K) >= lengths.unsqueeze(1))
        rest_mask = torch.zeros((B, self.n_workstations + self.n_robots + 1), dtype=torch.bool, device=device)
        src_key_padding_mask = torch.cat([vac_mask, rest_mask], dim=1)  # [B, L]

        attn_mask = None
        if self.use_bias:
            L_seq = seq.shape[1]
            dist_mat = batch['global']['attn_mask_distance'][:, :L_seq, :L_seq].to(device).unsqueeze(-1)
            
            # 1. 基础 Bias：所有位置默认使用 dist_bias_mlp (input: dist)
            bias = self.dist_bias_mlp(dist_mat)

            # 2. 特殊区域 Bias：Workstation 相关交互使用特定 MLP (input: dist + v)
            # 构造双特征矩阵 (dist, v)
            v_mat = batch['global']['attn_mask_v'][:, :L_seq, :L_seq].to(device).unsqueeze(-1)
            mat_2d = torch.cat([dist_mat, v_mat], dim=-1)
            
            K = n_selected_vacancies
            W = self.n_workstations
            R = self.n_robots
            
            ws_start = K
            ws_end = K + W
            rob_start = K + W
            rob_end = K + W + R
            
            # Vacancy <-> Workstation
            bias[:, :K, ws_start:ws_end] = self.vacancy_workstation_mlp(mat_2d[:, :K, ws_start:ws_end])
            bias[:, ws_start:ws_end, :K] = self.vacancy_workstation_mlp(mat_2d[:, ws_start:ws_end, :K])
            
            # Robot <-> Workstation
            bias[:, rob_start:rob_end, ws_start:ws_end] = self.robot_workstation_mlp(mat_2d[:, rob_start:rob_end, ws_start:ws_end])
            bias[:, ws_start:ws_end, rob_start:rob_end] = self.robot_workstation_mlp(mat_2d[:, ws_start:ws_end, rob_start:rob_end])

            # 3. Phase Token Bias：最后一行/列使用可学习参数 phase_attn
            bias[:, -1, :] = self.phase_attn
            bias[:, :, -1] = self.phase_attn
            
            bias = bias * self.alpha
            nhead = bias.shape[-1]
            attn_mask = bias.permute(0, 3, 1, 2).reshape(B * nhead, L_seq, L_seq)
            # 最终对应 MultiheadAttention attn_mask 参数
            # For a float mask, the mask values will be added to the attention weight. If both attn_mask and key_padding_mask are supplied, their types should match.
            
            # 修复 Warning: 将 boolean padding mask 转换为 float additive mask 以匹配 attn_mask 类型
            if src_key_padding_mask.dtype == torch.bool:
                new_mask = torch.zeros_like(src_key_padding_mask, dtype=attn_mask.dtype)
                new_mask.masked_fill_(src_key_padding_mask, float("-inf"))
                src_key_padding_mask = new_mask

            # pdb.set_trace()

        enc = self.transformer(seq, mask=attn_mask, src_key_padding_mask=src_key_padding_mask)
        # 截断到 vacancy + workstations + decision 部分
        enc = enc[:, :n_selected_vacancies + self.n_workstations + 1, :]
        return enc, seq, n_selected_vacancies, selected_idx, batch_sel

    # @profile
    def get_action_and_value(self, batch, action=None):
        device = self.device
        enc, seq, n_sel_vac, selected_idx, batch_used = self._prepare_enc(batch)

        # 计算 logits_small（对 enc 中的 vacancy+ws 部分）
        if self.multi_head:
            logits_small = self._multi_head_logits(enc, batch, n_sel_vac)
        else:
            logits_small = self.policy_head(enc[:, :-1, :]).squeeze(-1)  # [B, K + N_ws]

        B = logits_small.size(0)
        if selected_idx is not None:
            final_logits = torch.full((B, self.n_vacancies + self.n_workstations), self.neg_inf.item(), device=device, dtype=logits_small.dtype)
            final_logits.scatter_(1, selected_idx, logits_small[:, :n_sel_vac])
            final_logits[:, self.n_vacancies:] = logits_small[:, n_sel_vac:]
            logits = final_logits
        else:
            logits = logits_small

        action_mask = batch['global']["action_mask"]
        if action_mask is not None:
            mask = action_mask.to(device).bool()
            logits = logits.masked_fill(~mask, self.neg_inf.to(logits.dtype))
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()

        value_feat = torch.cat([
            batch['global']["num_orders_rest"].unsqueeze(-1),
            batch['global']["num_completed_soft_orders"].unsqueeze(-1),
            batch['global']["num_completed_requests"].unsqueeze(-1)
        ], dim=-1)
        return action, probs.log_prob(action), probs.entropy(), self.value_head(value_feat)
    
    # @profile
    def get_logits(self, batch):
        device = self.device
        enc, seq, n_sel_vac, selected_idx, batch_used = self._prepare_enc(batch)
        if self.multi_head:
            logits = self._multi_head_logits(enc, batch, n_sel_vac)
        else:
            logits = self.policy_head(enc[:, :-1, :]).squeeze(-1)
        B = logits.size(0)
        if selected_idx is not None:
            final_logits = torch.full((B, self.n_vacancies + self.n_workstations), self.neg_inf.item(), device=device, dtype=logits.dtype)
            final_logits.scatter_(1, selected_idx, logits[:, :n_sel_vac])
            final_logits[:, self.n_vacancies:] = logits[:, n_sel_vac:]
        else:
            final_logits = logits
        action_mask = batch['global']["action_mask"]
        if action_mask is not None:
            mask = action_mask.to(device).bool()
            final_logits = final_logits.masked_fill(~mask, self.neg_inf)
        return final_logits
    
    def get_value(self, batch, **kwargs):
        value_feat = torch.cat([
            batch['global']["num_orders_rest"].unsqueeze(-1), 
            batch['global']["num_completed_soft_orders"].unsqueeze(-1),
            batch['global']["num_completed_requests"].unsqueeze(-1)
        ], dim=-1)
        return self.value_head(value_feat)  # [B,1]

    def _multi_head_logits(self, enc, batch, n_vacancies):
        """
        enc: [B, L, D] (encoder outputs)
        n_vacancies: number of vacancy embeddings currently in enc (对于 get_logits 可传 n_selected_vacancies)
        返回 shape [B, n_vacancies + self.n_workstations] 的 logits（未 apply mask）
        """
        B = enc.size(0)
        dtype = enc.dtype
        device = enc.device
        fill_val = float(self.neg_inf.item())
        # 注意：这里使用传入的 n_vacancies 作为宽度（兼容 get_logits 的子集情况）
        total_width = n_vacancies + self.n_workstations
        logits = torch.full((B, total_width), fill_val, device=device, dtype=dtype)

        robots = batch['robots']
        next_idx = batch['global']['next_robot'].to(device)
        next_robot_state = robots['state'][torch.arange(B, device=device), next_idx]

        for ph in range(self.num_phases):
            sel = torch.nonzero(next_robot_state == ph, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            decision_emb = enc[sel, -1, :].unsqueeze(1)  # [n_sel,1,D]
            if ph in [RobotState.QUEUE.value, RobotState.RETURN.value]:
                # vacancy part 在 enc 的前 n_vacancies
                cand_emb = enc[sel, :n_vacancies, :]  # [n_sel, n_vacancies, D]
                cand_logits = self.policy_head[ph](decision_emb, cand_emb)  # [n_sel, n_vacancies]
                work_pad = torch.full((sel.numel(), self.n_workstations), fill_val, device=device, dtype=dtype)
                logits[sel] = torch.cat([cand_logits, work_pad], dim=-1)
            else:
                # workstation part 在 enc 的 n_vacancies : n_vacancies + N_ws
                cand_emb = enc[sel, n_vacancies:-1, :]  # 注意 enc 最后一个是 decision token
                cand_logits = self.policy_head[ph](decision_emb, cand_emb)  # [n_sel, N_ws]
                vac_pad = torch.full((sel.numel(), n_vacancies), fill_val, device=device, dtype=dtype)
                logits[sel] = torch.cat([vac_pad, cand_logits], dim=-1)
        return logits
