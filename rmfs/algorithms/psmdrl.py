import pdb

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from utils import load_layout


def dict_to_tensor(d, device=None, dtype=None):
    if isinstance(d, dict):
        return {key: dict_to_tensor(value, device=device, dtype=dtype) for key, value in d.items()}
    elif isinstance(d, (list, tuple)):
        tensor = torch.from_numpy(np.array(d))
    elif isinstance(d, np.ndarray):
        tensor = torch.from_numpy(d)
    else:
        return d

    if device is not None:
        tensor = tensor.to(device)
    if dtype is not None:
        tensor = tensor.to(dtype)

    return tensor

class MultiHeadAttention(torch.nn.Module):
    def __init__(self, model_config):
        super(MultiHeadAttention, self).__init__()
        self.n_heads = model_config["n_heads"]
        self.head_dim = model_config["embed_dim"] // model_config["n_heads"]
        assert self.head_dim * self.n_heads == model_config["embed_dim"], "embed_dim must be divisible by n_heads"

        self.q_linear = nn.Linear(model_config["embed_dim"], model_config["embed_dim"])
        self.k_linear = nn.Linear(model_config["embed_dim"], model_config["embed_dim"])
        self.v_linear = nn.Linear(model_config["embed_dim"], model_config["embed_dim"])
        self.out_linear = nn.Linear(model_config["embed_dim"], model_config["embed_dim"])
        self.scale = torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))

    def forward(self, q, k, v, mask=None):
        Q = self.q_linear(q)  # (B, N, embed_dim)
        K = self.k_linear(k)
        V = self.v_linear(v)
        B, _, _ = Q.shape
        Q = Q.view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)  # (B, n_heads, N, head_dim)
        K = K.view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        score = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, n_heads, N, N)
        if mask is not None:
            score = score.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(score, dim=-1)  # (B, n_heads, N, N)
        out = torch.matmul(attn, V)  # (B, n_heads, N, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.n_heads * self.head_dim)  # (B, N, embed_dim)
        out = self.out_linear(out)  # (B, N, embed_dim)
        return out


class EncoderBlock(torch.nn.Module):
    def __init__(self, model_config):
        super(EncoderBlock, self).__init__()
        self.mha = MultiHeadAttention(model_config)
        self.norm1 = nn.LayerNorm(model_config["embed_dim"])
        self.ffn = nn.Sequential(
            nn.Linear(model_config["embed_dim"], 4 * model_config["embed_dim"]),
            nn.ReLU(),
            nn.Linear(4 * model_config["embed_dim"], model_config["embed_dim"]),
        )
        self.norm2 = nn.LayerNorm(model_config["embed_dim"])

    def forward(self, x):
        x = self.norm1(x + self.mha(x, x, x))
        x = self.norm2(x + self.ffn(x))
        return x


# Encoder部分，编码输入的实体特征
class PSMDRLEncoder(torch.nn.Module):
    def __init__(self, model_config):
        super(PSMDRLEncoder, self).__init__()
        self.layers = nn.ModuleList([EncoderBlock(model_config) for _ in range(model_config["n_layers"])])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# Decoder部分，编码动作特征
class PSMDRLDecoder(torch.nn.Module):
    def __init__(self, model_config):
        super(PSMDRLDecoder, self).__init__()
        # [enc_output_avg, robot_first_action, robot_last_action]
        self.q_linear = nn.Linear(model_config["embed_dim"] * 3, model_config["embed_dim"])
        self.k_linear = nn.Linear(model_config["embed_dim"], model_config["embed_dim"])
        self.v_linear = nn.Linear(model_config["embed_dim"], model_config["embed_dim"])
        self.mha = MultiHeadAttention(model_config)

    def forward(self, enc_emb, first_action, last_action, mask):
        B, N, D = enc_emb.shape
        if first_action.dtype != torch.long:
            first_action = first_action.long()
        if last_action.dtype != torch.long:
            last_action = last_action.long()
        # 平均池化特征
        global_emb = torch.mean(enc_emb, dim=1)  # [B, embed_dim]
        # 第一个历史动作embedding
        first_emb = torch.zeros(B, D, device=enc_emb.device)
        valid_first = first_action >= 0
        if valid_first.any():
            first_emb[valid_first] = enc_emb[valid_first, first_action[valid_first]]
        # 上一个历史动作embedding
        last_emb = torch.zeros(B, D, device=enc_emb.device)
        valid_last = last_action >= 0
        if valid_last.any():
            last_emb[valid_last] = enc_emb[valid_last, last_action[valid_last]]
        hd = torch.cat([global_emb, first_emb, last_emb], dim=-1)  # [B, 3*embed_dim]
        Q = self.q_linear(hd).unsqueeze(1)  # [B, 1, embed_dim]
        K = self.k_linear(enc_emb)  # [B, N, embed_dim]
        V = self.v_linear(enc_emb)  # [B, N, embed_dim]
        out = self.mha(Q, K, V, mask)  # [B, 1, embed_dim]
        return out


# PSMDRL模型主体
class PSMDRLModel(torch.nn.Module):
    def __init__(self, model_config):
        super(PSMDRLModel, self).__init__()
        layout = load_layout(model_config["layout"])
        n_robots = model_config["n_robots"] if model_config["n_robots"] else len(layout["robots"])  # 机器人数量
        self.n_shelves = len(layout["shelves"])  # 货架数量
        self.n_workstations = len(layout["workstations"])  # 工作站数量
        self.n_storages = self.n_shelves  # storage数量等于货架数量
        self.num_actions = self.n_workstations + self.n_storages  # 动作数量

        # 停止动作的可学习嵌入向量
        self.empty_action_embedding = torch.nn.Parameter(torch.zeros(1, model_config["embed_dim"]))
        self.end_action_embedding = torch.nn.Parameter(torch.zeros(1, model_config["embed_dim"]))
        self.robot_mlp = nn.Linear(3, model_config["embed_dim"])
        self.workstation_mlp = nn.Linear(7, model_config["embed_dim"])
        self.storage_mlp = nn.Linear(4, model_config["embed_dim"])
        self.encoder = PSMDRLEncoder(model_config)
        self.decoder = PSMDRLDecoder(model_config)
        self.policy_head = nn.Linear(model_config["embed_dim"], self.num_actions)
        self.value_head = nn.Linear(model_config["embed_dim"], 1)
        nn.init.xavier_uniform_(self.empty_action_embedding)
        nn.init.xavier_uniform_(self.end_action_embedding)

    def _encode_entities(self, batch):
        """实体特征嵌入"""
        robots_feat = batch["robots"]
        shelves_feat = batch["shelves"]
        storage_feat = batch["vacancies"]
        ws = batch["workstations"]
        B = robots_feat["state"].shape[0]
        robots_feat["coord"] = robots_feat["coord"].float()
        # 机器人特征编码: [B, N_r, feat] -> MLP -> [B, N_r, embed_dim]
        robots_feat = torch.cat(
            [
                robots_feat["coord"].float(),
                robots_feat["state"].float().unsqueeze(-1),
            ],
            axis=-1,
        )
        robot_emb = self.robot_mlp(robots_feat)
        match_feat = torch.zeros_like(ws['distance'].unsqueeze(-1)).to(ws['distance'].device)
        feat_ws = torch.cat([
            ws['distance'].unsqueeze(-1),
            ws['coord'],
            match_feat,
            ws['num_requests'].unsqueeze(-1),
            ws['cost'].unsqueeze(-1),
            ws['load'].unsqueeze(-1),
        ], dim=-1) # [B, N_ws, ws_feat_dim]
        ws_emb = self.workstation_mlp(feat_ws)

        # 库存特征编码: [B, N_st, feat] -> MLP -> [B, N_st, embed_dim]
        storage_feat["coord"] = storage_feat["coord"].float()
        storage_feat["busy"] = storage_feat["state"] < self.n_shelves
        storage_feat = torch.cat([
            storage_feat["coord"].float(), 
            storage_feat["busy"].float().unsqueeze(-1),
            shelves_feat["num_requests"][:, :-1].float().unsqueeze(-1)
        ], axis=-1)
        storage_emb = self.storage_mlp(storage_feat)
        end_emb = self.end_action_embedding.expand(B, -1, -1)  # [B, 1, embed_dim]
        empty_emb = self.empty_action_embedding.expand(B, -1, -1)  # [B, 1, embed_dim]
        return torch.cat(
            [empty_emb, end_emb, robot_emb, ws_emb, storage_emb], dim=1
        )  # [B, 2+N_r+N_s+N_st, embed_dim]

    def get_action_and_value(self, batch, action=None):
        batch = dict_to_tensor(batch, dtype=torch.float32, device=self.end_action_embedding.device)
        entity_emb = self._encode_entities(batch)
        enc_emb = self.encoder(entity_emb)  # [B, 2+N_r+N_s+N_st, embed_dim]
        # policy
        robot_first_action = batch["global"]["robot_first_action"]  # [B]
        robot_last_action = batch["global"]["robot_last_action"]  # [B]
        mask = batch["global"]["action_mask"].unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 1+N_r+N_s+N_st]
        dec_emb = self.decoder(enc_emb[:, -self.num_actions:, :], robot_first_action, robot_last_action, mask)  # [B, 1, embed_dim]
        logits = self.policy_head(dec_emb).squeeze(1)  # [B, num_actions]
        mask = batch["global"]["action_mask"]  # [B, 1+N_r+N_s+N_st]
        logits = logits.masked_fill(mask == 0, -1e9)
        probs = Categorical(logits=logits)  # [B, num_actions]
        if action is None:
            action = probs.sample()  # [B]
        log_prob = probs.log_prob(action)  # [B]
        entropy = probs.entropy()  # [B]
        # value
        global_emb = torch.mean(enc_emb, dim=1)  # [B, embed_dim]
        value = self.value_head(global_emb).squeeze(1)  # [B]
        return action, log_prob, entropy, value

    def get_logits(self, batch):
        batch = dict_to_tensor(batch, dtype=torch.float32, device=self.end_action_embedding.device)
        entity_emb = self._encode_entities(batch)
        enc_emb = self.encoder(entity_emb)  # [B, 1+N_r+N_s+N_st, embed_dim]
        robot_first_action = batch["global"]["robot_first_action"]  # [B]
        robot_last_action = batch["global"]["robot_last_action"]  # [B]
        mask = batch["global"]["action_mask"].unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 1+N_r+N_s+N_st]
        dec_emb = self.decoder(enc_emb[:, -self.num_actions:, :], robot_first_action, robot_last_action, mask)  # [B, 1, embed_dim]
        logits = self.policy_head(dec_emb).squeeze(1)  # [B, num_actions]
        mask = batch["global"]["action_mask"]  # [B, 1+N_r+N_s+N_st]
        logits = logits.masked_fill(mask == 0, -1e9)
        logits = torch.softmax(logits, dim=-1)  # [B, num_actions]
        return logits

    def get_value(self, batch):
        batch = dict_to_tensor(batch, dtype=torch.float32, device=self.end_action_embedding.device)
        entity_emb = self._encode_entities(batch)
        enc_emb = self.encoder(entity_emb)  # [B, 1+N_r+N_s+N_st, embed_dim]
        global_emb = torch.mean(enc_emb, dim=1)  # [B, embed_dim]
        value = self.value_head(global_emb)  # [B, 1]
        return value


if __name__ == "__main__":
    obs = {
        "done": False,
        "robots": {
            "coord": np.array([[[1, 2]], [[3, 4]]], dtype=np.int32),
            "states": np.array([[0], [1]], dtype=np.int32),
            "chosed": np.array([[0], [1]], dtype=np.int32),
        },
        "shelves": {
            "coord": np.array([[[5, 6]], [[7, 8]]], dtype=np.int32),
            "demand": np.array([[10], [20]], dtype=np.int32),
            "robot": np.array([[1], [0]], dtype=np.int32),
        },
        "storages": {
            "coord": np.array([[[9, 10]], [[11, 12]]], dtype=np.int32),
            "busy": np.array([[1], [0]], dtype=np.int32),
        },
        "global": {
            "y_max": np.array([100], dtype=np.int32),
            "x_max": np.array([100], dtype=np.int32),
            "sku_max_num": np.array([50], dtype=np.int32),
            "decision_stage": np.array([0], dtype=np.int32),
            "robot_first_action": np.array([-1], dtype=np.int32),
            "robot_last_action": np.array([-1], dtype=np.int32),
            "action_mask": np.array([[1, 1, 1, 1], [0, 1, 0, 1]], dtype=np.int32),
        },
    }
    config = {
        "layout": "geekplus_51",
        "n_robots": 50,
        "embed_dim": 128,
        "n_layers": 3,
        "n_heads": 4,
    }
    model = PSMDRLModel(config)
