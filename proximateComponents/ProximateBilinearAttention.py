import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ProximateBilinearAttention(nn.Module):
    """
    采用双线性注意力机制的分层注意力实现，以增强关系提取能力。

    相较于点积注意力 (q^T * k)，双线性注意力 (q^T * W * k) 引入了一个
    可学习的权重矩阵 W，能够建模更复杂的 Query-Key 交互。
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super(ProximateBilinearAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # 标准注意力的参数
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        # 用于计算邻近注意力分数的参数
        self.W_Q_prime = nn.Linear(d_model, d_model)
        self.W_K_prime = nn.Linear(d_model, d_model)

        # --- 新增: 双线性注意力参数 ---
        # 用于主多头注意力的双线性变换矩阵 (作用于每个头)
        # 输入维度是 d_k，因为它在Q被分割到多头后应用
        self.W_bilinear = nn.Linear(self.d_k, self.d_k, bias=False)

        # 用于邻近分数计算的双线性变换矩阵 (作用于 d_model)
        # 输入维度是 d_model，因为它在分割到多头前应用
        self.W_bilinear_prime = nn.Linear(d_model, d_model, bias=False)
        # --- 结束新增 ---

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

        # 缩放因子
        self.scale = math.sqrt(d_model)  # 用于邻近分数
        self.scale_head = math.sqrt(self.d_k)  # 用于多头注意力

    def compute_neighboring_scores(self, x):
        """计算相邻token之间的注意力分数 (使用双线性变换)"""
        batch_size, seq_len, _ = x.size()

        # 计算查询和键
        q_prime = self.W_Q_prime(x)  # [batch_size, seq_len, d_model]
        k_prime = self.W_K_prime(x)  # [batch_size, seq_len, d_model]

        # --- 修改: 引入双线性变换 ---
        # 对 q_prime 应用变换矩阵 W'_bilinear: q' -> q' * W'_bilinear
        # 这一步是实现 q'^T * W * k 的关键
        q_prime_transformed = self.W_bilinear_prime(q_prime)

        # 前向分数: s_{i,i+1} = (x_i * W'_Q * W'_bilinear) · (x_{i+1} * W'_K) / ds
        scores_forward = torch.sum(
            q_prime_transformed[:, :-1] * k_prime[:, 1:],
            dim=-1
        ) / self.scale  # [batch_size, seq_len-1]

        # 后向分数: s_{i+1,i} = (x_{i+1} * W'_Q * W'_bilinear) · (x_i * W'_K) / ds
        scores_backward = torch.sum(
            q_prime_transformed[:, 1:] * k_prime[:, :-1],
            dim=-1
        ) / self.scale  # [batch_size, seq_len-1]
        # --- 结束修改 ---

        return scores_forward, scores_backward

    # _compute_affinity_scores 和 _build_attention_mask 方法无需修改
    # 因为它们只依赖于输入的分数，其内部逻辑保持不变。
    @staticmethod
    def _compute_affinity_scores(scores_forward, scores_backward, prev_affinity=None):
        """
        计算亲和度分数：â_{i,i+1} = (softmax(s_{i,i+1}) + softmax(s_{i+1,i})) / 2
        """
        affinity_forward = F.softmax(scores_forward, dim=-1)
        affinity_backward = F.softmax(scores_backward, dim=-1)
        affinity_scores = (affinity_forward + affinity_backward) / 2
        if prev_affinity is not None:
            affinity_scores = prev_affinity + (1 - prev_affinity) * affinity_scores
        return affinity_scores

    @staticmethod
    def _build_attention_mask(affinity_scores, seq_len):
        """
        完全向量化的注意力掩码构建
        """
        batch_size = affinity_scores.size(0)
        device = affinity_scores.device
        log_affinity = torch.log(affinity_scores.clamp(min=1e-10))
        padded_log = F.pad(log_affinity, (1, 0), value=0.0)
        cumsum_log = torch.cumsum(padded_log, dim=1)
        cumsum_expanded_i = cumsum_log.unsqueeze(2)
        cumsum_expanded_j = cumsum_log.unsqueeze(1)
        log_diff = cumsum_expanded_j - cumsum_expanded_i
        triu_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        mask = torch.eye(seq_len, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        mask = mask.masked_scatter(
            triu_mask.unsqueeze(0).expand(batch_size, -1, -1),
            torch.exp(log_diff)[triu_mask.unsqueeze(0).expand(batch_size, -1, -1)]
        )
        mask = mask + mask.transpose(1, 2) - torch.diag_embed(mask.diagonal(dim1=-2, dim2=-1))
        return mask

    def forward(self, x, prev_affinity=None):
        """前向传播"""
        batch_size, seq_len, _ = x.size()

        # 1. 计算双向邻近分数 (已更新为双线性)
        scores_forward, scores_backward = self.compute_neighboring_scores(x)

        # 2. 计算亲和度分数
        affinity_scores = self._compute_affinity_scores(
            scores_forward, scores_backward, prev_affinity
        )

        # 3. 构建注意力掩码
        attention_mask_C = self._build_attention_mask(affinity_scores, seq_len)

        # 4. 多头注意力计算
        Q = self.W_Q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # --- 修改: 引入双线性注意力分数计算 ---
        # 原始点积分数: scores = torch.matmul(Q, K.transpose(-2, -1))

        # 首先对 Q 应用双线性变换: Q -> Q * W_bilinear
        Q_transformed = self.W_bilinear(Q)  # Shape: [batch, n_heads, seq_len, d_k]

        # 然后计算变换后的 Q 与 K 的点积，这等价于 Q^T * W * K
        # Shape: [batch_size, n_heads, seq_len, seq_len]
        scores = torch.matmul(Q_transformed, K.transpose(-2, -1)) / self.scale_head
        # --- 结束修改 ---

        # 给注意力分数应用亲和度掩码（所有头共享）
        attention_mask_C = attention_mask_C.unsqueeze(1)  # Shape: [batch_size, 1, seq_len, seq_len]
        masked_scores = scores * attention_mask_C

        # 计算注意力权重和输出
        # 注意：这里需要对 masked_scores 进行 softmax。由于掩码是乘性的，
        # 值为0的区域在softmax后会变成一个很小的值，但不是真正的0。
        # 如果需要严格的masking，应使用加性掩码 (scores.masked_fill(mask == 0, -1e9))。
        # 但对于您设计的这种衰减式掩码，乘性是正确的。
        attn_weights = F.softmax(masked_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = torch.matmul(attn_weights, V)

        # 将多头结果拼接
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        output = self.W_O(context)

        # 残差连接和层归一化
        output = self.layer_norm(output + x)

        return output, affinity_scores