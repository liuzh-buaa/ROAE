import math
import pdb
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Dropout, Linear, Module
from torch.nn.modules.transformer import _get_activation_fn


def backward_hook(module, grad_input, grad_output):
    # for g in list(grad_output):
    #     if g is None:
    #         continue
    #     module.grads.append(g.abs().mean().item())
    if grad_input[0] is not None:
        # print('input')
        # print(grad_input[0], grad_input[0].shape, grad_input[0].sum())
        if grad_input[0].sum() < 1e-6:
            print(f'input {module}')
    if grad_output[0] is not None:
        # print('output')
        # print(grad_output[0], grad_output[0].shape, grad_output[0].sum())
        if grad_output[0].sum() < 1e-6:
            print(f'output {module}')
    # print(module)
    # pdb.set_trace()
    # if any(g.abs().min() < 1e-12 for g in list(grad_input) + list(grad_output) if g is not None):
    #     print(f"module {module} has nan grad")
    #     import pdb
    #     pdb.set_trace()
        
    # if any(torch.isnan(g).any() for g in list(grad_input) + list(grad_output) if g is not None):
    #     print(f"module {module} has nan grad")
    #     import pdb
    #     pdb.set_trace()
        # raise RuntimeError(f'NaN values detected in the gradient w.r.t. the input of {module}')
    
class MLP(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, embed_dim), nn.LeakyReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, x):
        return self.mlp(x)

class DistanceBias(nn.Module):
    """
    计算距离并将其转换为可学习的偏置项。
    这个模块接收点的坐标，计算它们之间的欧氏距离，
    然后通过一个小型网络将距离转换为偏置值。
    """
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        # 将距离值（1个维度）映射到一个更高维度的空间，然后再映射回头注意力头的数量
        self.distance_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_heads)
        )

    def forward(self, dist):
        """
        Args:
            dist (torch.Tensor): dist shape: (B, N, N)

        Returns:
            torch.Tensor: 距离偏置矩阵, shape [batch_size, num_heads, num_points, num_points]
        """

        # 将距离通过MLP转换为偏置
        # dist shape: (B, N, N, 1)
        dist_reshaped = dist.unsqueeze(-1)
        # bias shape: (B, N, N, num_heads)
        bias = self.distance_mlp(dist_reshaped)

        # 调整形状以匹配多头注意力的输出
        # (B, N, N, num_heads) -> (B, num_heads, N, N)
        bias = bias.permute(0, 3, 1, 2)
        return bias


class DistanceAwareTransformerEncoderLayer(Module):
    """
    一个支持空间距离偏置的Transformer编码器层。
    """
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="gelu", **kwargs):
        super().__init__()
        if kwargs['attn'] == 'multihead':
            self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.multi_ffn = False
        # 前馈网络部分
        if kwargs['ffn'] == 'base':
            self.linear1 = Linear(d_model, dim_feedforward)
            self.linear2 = Linear(dim_feedforward, d_model)
        elif kwargs['ffn'] == 'multi_ffn':
            self.num_entity_types = 4
            self.linear1 = nn.ModuleList([
                Linear(d_model, dim_feedforward)
                for _ in range(self.num_entity_types)
            ])
            self.linear2 = nn.ModuleList([
                Linear(dim_feedforward, d_model)
                for _ in range(self.num_entity_types)
            ])
            self.l = [0] * self.num_entity_types
            self.r = [0] * self.num_entity_types
            self.l[0], self.r[0] = 0, kwargs['n_shelves']
            self.l[1], self.r[1] = self.r[0], kwargs['n_shelves'] + kwargs['n_workstations']
            self.l[2], self.r[2] = self.r[1], kwargs['n_shelves'] + kwargs['n_workstations'] + kwargs['n_robots']
            self.l[3], self.r[3] = self.r[2], kwargs['n_shelves'] + kwargs['n_workstations'] + kwargs['n_robots'] + 1
            self.multi_ffn = True
        self.ffn = kwargs['ffn']

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = Dropout(dropout)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.activation = _get_activation_fn(activation)

    def forward(self, src, training=False, src_mask=None, src_key_padding_mask=None, dist_bias=None):
        """
        Args:
            src (torch.Tensor): 输入序列 (B, N, D_model)
            src_mask (torch.Tensor, optional): an additive mask that is applied before the softmax.
                                              形状 (N, N) 或 (B*num_heads, N, N).
                                              我们会把距离偏置加到这里。
            src_key_padding_mask (torch.Tensor, optional): a ByteTensor mask to indicate padding tokens. (B, N)
            dist_bias (torch.Tensor, optional): 我们的距离偏置 (B, num_heads, N, N)
        """
        # --- Self-Attention Block ---
        # 1. 准备注意力掩码
        if dist_bias is not None:
            # 如果已经有了一个掩码，就把距离偏置加在上面
            if src_mask is not None:
                # 需要确保 src_mask 可以和 dist_bias 正确广播
                src_mask = src_mask.unsqueeze(0).unsqueeze(0) # 变为 (1, 1, N, N)
                attn_mask = src_mask + dist_bias
            else:
                attn_mask = dist_bias
            
            # MultiheadAttention 期望的掩码是 (B*num_heads, N, N)
            # 我们需要将 (B, num_heads, N, N) -> (B*num_heads, N, N)
            batch_size, num_heads, num_points, _ = attn_mask.shape
            attn_mask = attn_mask.reshape(batch_size * num_heads, num_points, num_points)
        else:
            attn_mask = src_mask

        # 2. 计算自注意力
        # 注意：我们将 attn_mask 传入 self_attn
        # x shape: (B, N, D_model)
        x = src
        x = self.norm1(x + self._sa_block(x))
        
        # --- Feed-Forward Block ---
        x = self.norm2(x + self._ff_block(x, training))

        return x

    # self-attention block
    def _sa_block(self, x):
        x, _ = self.self_attn(x, x, x)
        return self.dropout1(x)

    # feed-forward block
    def _ff_block(self, x, training):
        if self.ffn == 'multi_ffn':
            x = torch.cat([self.linear1[i](x[:, self.l[i]: self.r[i], :]) for i in range(self.num_entity_types)], dim=1)
            x = self.activation(x)
            x = self.dropout(x)
            x = torch.cat([self.linear2[i](x[:, self.l[i]: self.r[i], :]) for i in range(self.num_entity_types)], dim=1)
        elif self.ffn == 'moe':
            x = self.moe(x, training)
        else:
            x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)
    

class DistanceAwareTransformer(nn.Module):
    def __init__(self, num_layers, d_model, nhead, 
                 dim_feedforward=2048, dropout=0.1, num_special_tokens=1, hidden_dim=64,
                 **kwargs):
        super().__init__()
        # ... 其他初始化 ...
        self.num_special_tokens = num_special_tokens # 例如，只有 <cls>

        # 为 <cls> 与真实点之间的关系创建一个可学习的偏置
        # 形状是 (num_heads, 1) 以便广播
        self.cls_point_bias = nn.Parameter(torch.randn(nhead, 1))

        # 为 <cls> 与自身的关系创建一个可学习的偏置
        self.cls_self_bias = nn.Parameter(torch.randn(nhead, 1))

        self.d_model = d_model
        
        # 1. 输入层：将点的特征和坐标都映射到 d_model 维度
        # 这是一个可选的设计，但很常见。也可以只用特征。
        
        # 2. 距离偏置计算模块
        self.distance_bias = DistanceBias(hidden_dim=hidden_dim, num_heads=nhead)
        
        # 3. 堆叠我们自定义的 Transformer Encoder Layers
        # 我们不能用 nn.TransformerEncoder, 因为它不能逐层传递 dist_bias
        # 所以我们自己用 nn.ModuleList 来管理这些层
        self.encoder_layers = nn.ModuleList([
            DistanceAwareTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, **kwargs)
            for _ in range(num_layers)
        ])
        self.ffn = kwargs['ffn']

    def forward(self, point_features, training=False, dist=None, src_key_padding_mask=None):
        """
        Args:
            point_features (torch.Tensor): 点的特征 (B, N, input_feat_dim)
            dist (torch.Tensor): (B, N, N)
            src_key_padding_mask (torch.Tensor, optional): a ByteTensor mask to indicate padding tokens. (B, N)
        """
        # 1. 将输入特征投影到模型维度
        src = point_features # (B, N, d_model)
        
        if dist is not None:
            # 2. 计算距离偏置
            # dist_bias shape: (B, num_heads, N, N)
            dist_bias = self.distance_bias(dist)

            B, nhead, N_points, _ = dist_bias.shape
            N_total_seq = point_features.size(1) # 总序列长度，包括 <cls> 和 <pad>

            # 2. 创建一个完整的、用0填充的总偏置矩阵
            # final_bias shape: (B, num_heads, N_total_seq, N_total_seq)
            final_bias = torch.zeros(B, nhead, N_total_seq, N_total_seq, device=point_features.device)

            # 3. 将真实点之间的偏置 "粘贴" 到正确的位置
            # 假设 <cls> 在第 -1 个位置
            s_idx = 0 # 开始索引
            e_idx = s_idx + N_points        # 结束索引
            final_bias[:, :, s_idx:e_idx, s_idx:e_idx] = dist_bias

            # 4. 填充 <cls> 与真实点之间的偏置
            # <cls> -> points
            final_bias[:, :, -1, s_idx:e_idx] = self.cls_point_bias
            # points -> <cls>
            final_bias[:, :, s_idx:e_idx, -1] = self.cls_point_bias

            # 5. 填充 <cls> 与自身的偏置
            final_bias[:, :, -1, -1] = self.cls_self_bias.squeeze(-1)
        else:
            final_bias = None

        # 3. 依次通过每个 Transformer Encoder Layer
        output = src
        for layer in self.encoder_layers:
            if self.ffn == 'moe':
                output = layer(
                    output, 
                    training
                )
            else:
                output = layer(
                    output, 
                    dist_bias=final_bias,
                    src_key_padding_mask=src_key_padding_mask
                )
        
        return output


class AttentionLogitsHead(nn.Module):
    """
    实现基于决策主体 (DM) Query 的注意力机制，直接使用 QK^T 结果作为 Logits。
    
    - 对 DM Embedding (Q) 和 Candidate Embeddings (K) 进行线性投影。
    - Logits = (Q_proj @ K_proj.T) / sqrt(d_k)
    """
    def __init__(self, d_model: int, proj=True):
        super().__init__()
        self.d_model = d_model
        
        # 定义 Query 和 Key 的投影层
        # 在多头注意力中，这些层通常会投影到 d_model，然后内部切分
        # 为了简化和直接性，我们直接投影到 d_model
        if proj:
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
        else:
            self.query = lambda x: x
            self.value = lambda x: x
        # 注意力缩放因子：1 / sqrt(d_model)
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, dm_embedding: torch.Tensor, cand_embeddings: torch.Tensor, cand_mask: torch.Tensor=None):
        """
        dm_embedding: 决策主体 Token 的 Embedding (B, 1, d_model)
        cand_embeddings: 所有候选对象 Token 的 Embeddings (B, N, d_model)
        cand_mask: 动态掩码，True/1 为有效候选，False/0 为无效 (B, N)
        """
        B, N, D = cand_embeddings.shape
        
        # 1. 线性投影 Q 和 K
        # Q' shape: (B, 1, d_model)
        Q_proj = self.q_proj(dm_embedding)
        # K' shape: (B, N, d_model)
        K_proj = self.k_proj(cand_embeddings)
        # 2. 计算 Logits (Q' @ K'^T / sqrt(d_model))
        
        # Matmul (B, 1, D) @ (B, D, N) -> (B, 1, N)
        # torch.transpose(K_proj, 1, 2) 执行 K^T
        raw_logits = torch.matmul(Q_proj, K_proj.transpose(1, 2))
        
        # 应用缩放因子
        raw_logits = raw_logits * self.scale
        
        # 移除长度维度 1
        logits = raw_logits.squeeze(1) # shape: (B, N)
        # print(logits.max(), logits.min())
        # 3. 应用动态掩码 (在 Softmax 之前)
        
        # 创建用于掩码的张量：无效位置为负无穷
        # torch.where(condition, x, y) -> condition 为 True 时取 x，否则取 y
        # 我们希望在 mask == False 的位置加上负无穷
        
        # 使用 torch.where 来确保只在无效位置 (False) 加上负无穷
        # .to(logits.dtype) 确保数据类型匹配
        if cand_mask:
            # 将布尔掩码转换为浮点数，并用极小值填充无效位置
            # 注意：这里我们使用 float().masked_fill 是一种更稳定的做法
            mask_inf = cand_mask.float().masked_fill(cand_mask == 0, float('-inf')).masked_fill(cand_mask == 1, 0.0)
            
            # Logits 修正：只有无效位置会加上负无穷 (因为有效位置加的是 0.0)
            logits = logits + mask_inf
        
        return logits
    
class Normalization(nn.Module):
    """统一封装多种归一化层：
    - 支持 batch / instance / layer / rms（RMSNorm）
    - 对于 batch/instance 使用 PyTorch 的实现，需要注意维度转换
    - 若传入非法类型，会记录错误并在 forward 时直接返回输入
    """
    def __init__(self, embed_dim, normalization="batch"):
        super(Normalization, self).__init__()
        if normalization != "layer":
            normalizer_class = {
                "batch": nn.BatchNorm1d,
                "instance": nn.InstanceNorm1d,
            }.get(normalization, None)
            # BatchNorm1d / InstanceNorm1d 的构造需要 embed_dim，并允许可学习仿射变换
            self.normalizer = (
                normalizer_class(embed_dim, affine=True)
                if normalizer_class is not None
                else None
            )
        else:
            # 使用自定义 layer-like 标识，实际在 forward 中按维度手动计算
            self.normalizer = "layer"

    def forward(self, x):
        # x 形状约定为 (B, N, E)
        if isinstance(self.normalizer, nn.BatchNorm1d):
            # BatchNorm1d 接受 (B*N, E)，所以要 reshape 后再恢复
            return self.normalizer(x.view(-1, x.size(-1))).view(*x.size())
        elif isinstance(self.normalizer, nn.InstanceNorm1d):
            # InstanceNorm1d 接受 (B, E, N)
            return self.normalizer(x.permute(0, 2, 1)).permute(0, 2, 1)
        elif self.normalizer == "layer":
            # 简单实现的 layer-like normalization：按 (1,2) 维度（N 和 E 的组合）计算均值与方差
            return (x - x.mean((1, 2)).view(-1, 1, 1)) / torch.sqrt(
                x.var((1, 2)).view(-1, 1, 1) + 1e-05
            )
        else:
            # 未知 normalizer 的情况下直接断言并返回原始 x
            assert self.normalizer is None, "Unknown normalizer type {}".format(
                self.normalizer
            )
            return x
    
class AFTFull(nn.Module):
    """AFT-Full 模块（attention-free transformer full variant）
    - 使用 Q,K,V 的线性变换和一个自定义的基于 adapt_bias 的聚合
    - 论文/实现中只用了单头（hidden_dim 就是单个 head 的维度）
    - forward 中需要提供 adapt_bias 以控制 token 间交互强度
    """
    def __init__(self, dim, hidden_dim=128):
        super().__init__()
        """
        dim: token embedding 大小（输入 / 输出）
        hidden_dim: 内部 Q/K/V 的维度（相当于单个 head 的维度）
        """
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.to_q = nn.Linear(dim, hidden_dim)
        self.to_k = nn.Linear(dim, hidden_dim)
        self.to_v = nn.Linear(dim, hidden_dim)
        self.project = nn.Linear(hidden_dim, dim)

    def forward(self, x, y=None, adapt_bias=None):
        # x: (B, T, dim)  query
        # y: (B, T, dim)  key/value，若为 None 则等于 x
        B, T, _ = x.shape
        if y is None:
            y = x
        Q = self.to_q(x).view(B, T, self.hidden_dim)
        K = self.to_k(y).view(B, T, self.hidden_dim)
        V = self.to_v(y).view(B, T, self.hidden_dim)
        Q_sig = torch.sigmoid(Q)

        # adapt_bias 需要是 (B, T, T) 或与输入对齐的形状
        # 实现中对 adapt_bias 与 K 做 softmax / exp 等变换，构造加权和。
        adapt_bias = torch.softmax(adapt_bias, dim=-1)
        K = torch.softmax(K, dim=1)
        # temp = exp(adapt_bias) @ ( exp(K) * V )
        temp = torch.exp(adapt_bias) @ torch.mul(torch.exp(K), V)
        # 除以 denom = exp(adapt_bias) @ exp(K) 来归一化
        weighted = temp / (torch.exp(adapt_bias) @ torch.exp(K))

        # 用 gate sigmoided Q 与 weighted 相乘，再投影回 dim
        Yt = torch.mul(Q_sig, weighted)
        Yt = Yt.view(B, T, self.hidden_dim)
        Yt = self.project(Yt)

        return Yt
    

class FeedForward(nn.Module):
    """基础的两层前馈网络（ReLU 激活）：
    - 备用实现，当不使用 ParallelGatedMLP 时作为 FFN
    """
    def __init__(
        self,
        embed_dim: int = 256,
        feedforward_hidden: int = 512,
    ):
        super().__init__()
        self.W1 = nn.Linear(embed_dim, feedforward_hidden)
        self.W2 = nn.Linear(feedforward_hidden, embed_dim)

    def forward(self, input1):
        # input1: (B, P, E) -> W1 -> ReLU -> W2 -> (B, P, E)
        return self.W2(F.relu(self.W1(input1)))


class TransformerFFN(nn.Module):
    """变体的前馈网络封装：
    - 支持使用 ParallelGatedMLP（并行门控 MLP）或普通两层 FeedForward
    - 同时包含两次Normalization 在模块字典中便于组合使用
    """
    def __init__(
        self,
        embed_dim: int = 256,
        feedforward_hidden: int = 512,
        normalization: Optional[str] = "instance",
    ):
        super().__init__()

        ffn = FeedForward(embed_dim=embed_dim, feedforward_hidden=feedforward_hidden)

        self.ops = nn.ModuleDict(
            {
                # norm1 与 norm2 用于在前馈网络前后做归一化
                "norm1": Normalization(embed_dim=embed_dim, normalization=normalization),
                "ffn": ffn,
                "norm2": Normalization(embed_dim=embed_dim, normalization=normalization),
            }
        )

    def forward(self, x, x_old):
        # x: 当前残差输入，x_old: 上一步残差（用于 skip connection）
        x = self.ops["norm1"](x_old + x)
        x = self.ops["norm2"](x + self.ops["ffn"](x))

        return x


class Attn_Free_Layer(nn.Module):
    """AttnFree 的基本块：
    - 包含：归一化 -> AFTFull（基于 adapt_bias）-> 线性融合 -> 前馈网络
    - angle_distance_fusion 负责计算 NAB（Neural Adaptive Bias）
    - alpha 可学习标量用于缩放 adapt_bias
    """
    def __init__(
        self,
        embed_dim: int = 128,
        feedforward_hidden: int = 512,
        normalization: Optional[str] = "instance",
        **kwargs,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        # alpha 标量用于缩放 adapt_bias 的强度
        self.alpha = nn.Parameter(torch.ones(1))
        # AFTFull 操作：query 来自 row_emb，key/value 来自 col_emb
        self.attn_free = AFTFull(dim=embed_dim, hidden_dim=embed_dim)
        # 多头/通道合并（此处维度保持一致，作用同线性投影）
        self.multi_head_combine = nn.Linear(embed_dim, embed_dim)
        # 距离/角度融合器（用于生成 adapt_bias）
        self.angle_distance_fusion = None
        # 前馈网络（包含归一化）
        self.feed_forward = TransformerFFN(
            embed_dim=embed_dim,
            feedforward_hidden=feedforward_hidden,
            normalization=normalization,
        )
        self.norm3 = Normalization(embed_dim=embed_dim, normalization=normalization)

    def forward(self, x, cost_mat, coords, duration_mat=None):
        """
        x: (B, N, E)  输入嵌入
        cost_mat: (B, N, N)  节点之间的 cost/distance 矩阵（用于 dist_emb）
        coords: (B, N, 2)   节点坐标（用于计算角度）
        duration_mat: (B, N, N) 可选的持续时间矩阵
        """

        # 计算 Neural Adaptive Bias (NAB)，并用可学习 alpha 缩放
        adapt_bias = (
            self.angle_distance_fusion(coords, cost_mat, duration_mat) * self.alpha
        )
        # AFTFull：以 row_emb 为 query，col_emb 为 kv，传入 adapt_bias
        out_concat = self.attn_free(x, y=x, adapt_bias=adapt_bias)

        # 线性合并（multi-head 合并或通道投影）并做归一化
        multi_head_out = self.multi_head_combine(out_concat)
        multi_head_out = self.norm3(multi_head_out)

        # 前馈网络：输入是 multi_head_out，与原始 row_emb 做残差/归一化组合
        ffn_out = self.feed_forward(multi_head_out, x)

        return ffn_out


class AttnFreeNet(nn.Module):
    """多层堆叠的 Attn-Free 网络（由若干 Attn_Free_Layer 组成）
    - 用于对行列嵌入进行逐层交互与变换
    - forward 接受 row_emb, col_emb, cost_mat, coords, 可选 duration_mat
    """
    def __init__(
        self,
        embed_dim: int = 128,
        feedforward_hidden: int = 512,
        num_layers: int = 3,
        normalization: Optional[str] = "instance",
        **kwargs,
    ):
        super().__init__()
        # 按 num_layers 构造层列表
        self.layers = nn.ModuleList(
            [
                Attn_Free_Layer(
                    embed_dim=embed_dim,
                    feedforward_hidden=feedforward_hidden,
                    normalization=normalization,
                    **kwargs,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x, cost_mat, coords, duration_mat=None):
        # 逐层调用，每层返回新的 row_emb 和 col_emb
        for layer in self.layers:
            x = layer(x, cost_mat, coords, duration_mat)

        return x