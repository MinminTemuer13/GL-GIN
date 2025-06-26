import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ProximateDotProductAttention(nn.Module):
    """正确实现的分层注意力机制"""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super(ProximateDotProductAttention, self).__init__()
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

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

        # 缩放因子
        self.scale = math.sqrt(d_model)

    def compute_neighboring_scores(self, x):
        """计算相邻token之间的注意力分数"""
        batch_size, seq_len, _ = x.size()

        # 计算查询和键
        q_prime = self.W_Q_prime(x)  # [batch_size, seq_len, d_model]
        k_prime = self.W_K_prime(x)  # [batch_size, seq_len, d_model]

        # 前向分数: s_{i,i+1} = (x_i * W'_Q) · (x_{i+1} * W'_K) / ds
        scores_forward = torch.sum(
            q_prime[:, :-1] * k_prime[:, 1:],
            dim=-1
        ) / self.scale  # [batch_size, seq_len-1]

        # 后向分数: s_{i+1,i} = (x_{i+1} * W'_Q) · (x_i * W'_K) / ds
        scores_backward = torch.sum(
            q_prime[:, 1:] * k_prime[:, :-1],
            dim=-1
        ) / self.scale  # [batch_size, seq_len-1]

        return scores_forward, scores_backward

    @staticmethod
    def _compute_affinity_scores(scores_forward, scores_backward, prev_affinity=None):
        """
        计算亲和度分数：â_{i,i+1} = (softmax(s_{i,i+1}) + softmax(s_{i+1,i})) / 2
        """
        batch_size = scores_forward.size(0)

        # 对每个分数单独计算softmax（element-wise）
        affinity_forward = F.softmax(scores_forward, dim=-1)
        affinity_backward = F.softmax(scores_backward, dim=-1)

        # 平均
        affinity_scores = (affinity_forward + affinity_backward) / 2

        # 考虑多层亲和度的计算，确保层间单调递增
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

        # 使用log-sum-exp技巧
        log_affinity = torch.log(affinity_scores.clamp(min=1e-10))  # [batch_size, seq_len-1]

        # 在前面补0，计算累积和
        padded_log = F.pad(log_affinity, (1, 0), value=0.0)
        cumsum_log = torch.cumsum(padded_log, dim=1)  # [batch_size, seq_len]

        # 广播计算所有(i,j)对的log差值
        # cumsum_log[:, j] - cumsum_log[:, i] for all i < j
        cumsum_expanded_i = cumsum_log.unsqueeze(2)  # [batch_size, seq_len, 1]
        cumsum_expanded_j = cumsum_log.unsqueeze(1)  # [batch_size, 1, seq_len]

        # 计算差值矩阵
        log_diff = cumsum_expanded_j - cumsum_expanded_i  # [batch_size, seq_len, seq_len]

        # 创建上三角掩码
        triu_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()

        # 初始化为单位矩阵
        mask = torch.eye(seq_len, device=device).unsqueeze(0).expand(batch_size, -1, -1)

        # 在上三角部分应用exp(log_diff)
        mask = mask.masked_scatter(
            triu_mask.unsqueeze(0).expand(batch_size, -1, -1),
            torch.exp(log_diff)[triu_mask.unsqueeze(0).expand(batch_size, -1, -1)]
        )

        # 对称化
        mask = mask + mask.transpose(1, 2) - torch.diag_embed(mask.diagonal(dim1=-2, dim2=-1))

        return mask


    def forward(self, x, prev_affinity=None):
        """前向传播"""
        batch_size, seq_len, _ = x.size()

        # 1. 计算双向邻近分数
        scores_forward, scores_backward = self.compute_neighboring_scores(x)

        # 2. 计算亲和度分数
        affinity_scores = ProximateDotProductAttention._compute_affinity_scores(
            scores_forward, scores_backward, prev_affinity
        )

        # 3. 构建注意力掩码
        attention_mask_C = ProximateDotProductAttention._build_attention_mask(affinity_scores, seq_len)

        # 4. 多头注意力计算
        Q = self.W_Q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # 注意力分数
        # Shape: [batch_size, n_heads, seq_len, seq_len]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 给注意力分数应用亲和度掩码（所有头共享）（使用乘性掩码）
        # Shape: [batch_size, 1, seq_len, seq_len]
        attention_mask_C = attention_mask_C.unsqueeze(1)
        masked_scores = scores * attention_mask_C

        # 计算注意力权重和输出
        attn_weights = self.dropout(masked_scores)
        context = torch.matmul(attn_weights, V)

        # 将多头结果拼接
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        output = self.W_O(context)

        # 残差连接和层归一化
        output = self.layer_norm(output + x)

        return output, affinity_scores
