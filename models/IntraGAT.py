import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from models.ProximateAttentionMask import ProximateAttentionMask
from models.RotrayPositionalEmbedding import apply_rotary_pos_emb, RotaryEmbedding


class HomogeneousGATLayer(nn.Module):
    """
    一个为"槽位"之间交互设计的图注意力层。
    """
    def __init__(self, hidden_dim, n_heads, dropout, ro_pe):
        """
        Args:
            hidden_dim (int): 意图和槽位节点的内部表示维度。
            n_heads (int): 多头注意力的头数。
            dropout (float): Dropout比率。
        """
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"

        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        # 1. 定义独立的Q,K,V投影矩阵
        self.w_q = nn.Linear(hidden_dim, hidden_dim)
        self.w_k = nn.Linear(hidden_dim, hidden_dim)
        self.w_v = nn.Linear(hidden_dim, hidden_dim)

        # 2. 邻近注意力掩码
        self.proximate_masks = ProximateAttentionMask(hidden_dim)

        # 3. 聚合后的输出层
        self.fc = nn.Linear(hidden_dim, hidden_dim)

        # 4. 正则化
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

        # 5. 旋转位置编码
        self.ro_pe = ro_pe

    def _attention(self, q, k, v, affinity_mask):
        """
        标准的缩放点积多头注意力计算。
        q, k, v: [B, n_heads, N, head_dim]
        """
        B, _, N, _ = q.shape

        # 添加旋转位置编码
        # Shape: [1, 1, N, head_dim],（第一个参数QKV都可以）
        cos, sin = self.ro_pe(q, seq_len=N)
        # Shape: [B, n_heads, N, head_dim]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 给注意力分数应用亲和度掩码（使用乘性掩码）
        # Shape: [batch_size, 1, seq_len, seq_len]
        masked_scores = scores * affinity_mask.unsqueeze(1)

        # 注意力权重计算和输出（先归一化）
        attn_weights = F.softmax(masked_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 聚合Value
        output = torch.matmul(attn_weights, v)  # [B, n_heads, N, head_dim]
        return output

    def forward(self, h, padding_mask, prev_affinities=None):
        # h_intent_initial: [B, N, in_features]
        # h_slot_initial: [B, N, in_features]
        B, N, _ = h.shape

        # 准备Q, K, V
        q = self.w_q(h)
        k = self.w_k(h)
        v = self.w_v(h)

        # 步骤 2: 为每个关系计算注意力聚合结果
        # [B, N, hidden_dim] -> [B, n_heads, N, head_dim]

        # 计算临近注意力掩码
        proximate_mask, prev_affinities = self.proximate_masks(h, h, padding_mask, prev_affinities)

        # 意图节点的更新来源
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        agg = self._attention(q, k, v, proximate_mask)
        agg = agg.transpose(1, 2).contiguous().view(B, N, self.hidden_dim)

        # 步骤 3: 聚合来自不同关系的信息
        h_updated = self.fc(agg)

        # 步骤 4: 残差连接和层归一化 (类似Transformer Block)
        h = self.norm(h + self.dropout(h_updated))

        return h, prev_affinities
