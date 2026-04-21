import torch
from torch import nn
import numpy as np
from qpth.qp import QPFunction


def _num_heads_for_embed(embed_dim: int, preferred: int = 4) -> int:
    """MultiheadAttention 要求 embed_dim 整除 num_heads。"""
    for h in (preferred, 8, 2, 1):
        if h > 0 and embed_dim % h == 0:
            return h
    return 1


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """
    专门为强化学习设计的正交初始化函数
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class SimplifiedAttentionBlock(nn.Module):
    def __init__(self, n_stocks, n_features, embed_dim=64, num_heads=None):
        super().__init__()
        self.n_stocks = n_stocks
        self.n_features = n_features

        if num_heads is None:
            num_heads = _num_heads_for_embed(embed_dim, 4)

        # 1. 特徵嵌入：(Batch, N, n_features) -> (Batch, N, embed_dim)
        self.embedding = nn.Linear(n_features, embed_dim)

        # 2. 多頭自注意力（序列長度 = N，隨資料集標的數變化）
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads=num_heads, batch_first=True
        )
        
        # 3. 层归一化 (LayerNorm)
        self.ln = nn.LayerNorm(embed_dim)
        
        # 4. 初始化
        layer_init(self.embedding)

    def forward(self, x):
        batch_size = x.shape[0]
        x = x.view(batch_size, self.n_stocks, self.n_features)

        e = self.embedding(x)
        attn_output, _ = self.attn(e, e, e)
        x_processed = self.ln(attn_output + e)
        return x_processed.reshape(batch_size, -1)

class FeedForwardNN(nn.Module):
    def __init__(self, in_dim, out_dim, n_stocks, llm_embed_dim=0):
        super().__init__()
        self.n_stocks = int(n_stocks)
        if in_dim % self.n_stocks != 0:
            raise ValueError(
                f"obs_dim={in_dim} 無法整除 n_stocks={self.n_stocks}；"
                "請確認 DataLoader.N_features 與 PortfolioEnv.F_features 一致。"
            )
        self.n_features = in_dim // self.n_stocks
        self.llm_embed_dim = llm_embed_dim
        embed_dim = 64

        self.attention_block = SimplifiedAttentionBlock(
            self.n_stocks, self.n_features, embed_dim=embed_dim
        )
        
        # 第二部分：深度 MLP 映射层
        # 输入维度变为 n_stocks * embed_dim
        mid_dim = self.n_stocks * embed_dim + self.llm_embed_dim
        hidden_size = 512
        
        self.mlp = nn.Sequential(
            layer_init(nn.Linear(mid_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            # 输出层 std=0.01 保证初始权重接近均匀分布
            layer_init(nn.Linear(hidden_size, out_dim), std=0.01)
        )
        
    def forward(self, obs, llm_embedding=None):
        if isinstance(obs, np.ndarray):
            obs = torch.tensor(obs, dtype=torch.float)
        
        # 1. 经过注意力块提取截面相关性
        x = self.attention_block(obs)
        if self.llm_embed_dim > 0:
            if llm_embedding is None:
                llm_embedding = torch.zeros(
                    (x.shape[0], self.llm_embed_dim), device=x.device, dtype=x.dtype
                )
            x = torch.cat([x, llm_embedding], dim=-1)
        # 2. 经过 MLP 得到理想偏好权重 w_ideal
        return self.mlp(x)

class ConstrainedActor(FeedForwardNN):
    def __init__(self, obs_dim, act_dim, matrix_builder, n_stocks, llm_embed_dim=0):
        super().__init__(obs_dim, act_dim, n_stocks, llm_embed_dim=llm_embed_dim)
        self.builder = matrix_builder
        # 初始化 qpth 求解器层，回测精度建议保持 1e-4
        self.qp_layer = None
        if self.builder is not None:
            self.qp_layer = QPFunction(verbose=-1, check_Q_spd=False, eps=1e-4, maxIter=10)

    def get_constrained_action(self, w_ideal, B_J, P_k, F):
        """
        w_ideal: 神经网络输出的原始动作 (Batch, N)
        B_J, P_k: 基准行业与因子暴露 (Batch, Dim)
        F: 因子矩阵 (Batch, N, Fac)
        """
        # 确保输入是 2D
        if w_ideal.ndimension() == 1:
            w_ideal = w_ideal.unsqueeze(0)
            
        batch_size = w_ideal.size(0)
        device = w_ideal.device
        if self.builder is None or self.qp_layer is None:
            return torch.softmax(w_ideal, dim=-1)
        
        # 1. 准备 Q, p (目标：Minimize ||w - w_ideal||^2)
        Q = self.builder.Q.unsqueeze(0).expand(batch_size, -1, -1).to(device)
        p = -2.0 * w_ideal
        
        # 2. 准备 G, h, A, b
        G, h = self.builder.build_gh(B_J, P_k, F)
        A = self.builder.A.unsqueeze(0).expand(batch_size, -1, -1).to(device)
        b = self.builder.b.unsqueeze(0).expand(batch_size, -1).to(device)
        
        try:
            Q = Q + torch.eye(Q.size(-1), device=device) * 1e-4
            w_constrained = self.qp_layer(Q, p, G, h, A, b)

            if torch.isnan(w_constrained).any():
                return torch.ones_like(w_ideal) / w_ideal.size(-1)

            return w_constrained

        except Exception:
            return torch.ones_like(w_ideal) / w_ideal.size(-1)