import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ProximateAdditiveAttention(nn.Module):
    """正确实现的分层注意力机制"""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super(ProximateAdditiveAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # 标准注意力的参数
        self.w_qkv = nn.Linear(d_model, d_model * 3)
        self.attn_scorer_q = nn.Linear(self.d_k, 1, bias=False)
        self.attn_scorer_k = nn.Linear(self.d_k, 1, bias=False)
        self.w_out = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

        # 用于计算邻近注意力分数的参数
        self.neighbor_scorer_forward = nn.Linear(d_model * 2, 1)
        self.neighbor_scorer_backward = nn.Linear(d_model * 2, 1)

        # 缩放因子
        self.ds = math.sqrt(d_model)

    def compute_neighboring_scores(self, x):
        """计算相邻token之间的注意力分数"""
        batch_size, seq_len, _ = x.size()

        # 前向分数: score(x_i, x_{i+1})
        x_forward_pairs = torch.cat([x[:, :-1], x[:, 1:]], dim=-1)  # [B, S-1, 2*D]
        scores_forward = self.neighbor_scorer_forward(x_forward_pairs).squeeze(-1)  # [B, S-1]

        # 后向分数: score(x_{i+1}, x_i)
        x_backward_pairs = torch.cat([x[:, 1:], x[:, :-1]], dim=-1)  # [B, S-1, 2*D]
        scores_backward = self.neighbor_scorer_backward(x_backward_pairs).squeeze(-1)  # [B, S-1]

        return scores_forward, scores_backward

    @staticmethod
    def _compute_affinity_scores(scores_forward, scores_backward, prev_affinity=None):
        """
        计算亲和度分数：â_{i,i+1} = (softmax(s_{i,i+1}) + softmax(s_{i+1,i})) / 2
        """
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
        affinity_scores = ProximateAdditiveAttention._compute_affinity_scores(
            scores_forward, scores_backward, prev_affinity
        )

        # 3. 构建注意力掩码
        attention_mask_C = ProximateAdditiveAttention._build_attention_mask(affinity_scores, seq_len)

        # 4. 多头注意力计算
        qkv = self.w_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # 分别计算 W_q*q 和 W_k*k
        # attn_scorer_q(q): [B, H, S, Dk] -> [B, H, S, 1]
        e_q = self.attn_scorer_q(q)
        # attn_scorer_k(k): [B, H, S, Dk] -> [B, H, S, 1]
        e_k = self.attn_scorer_k(k)

        # 利用广播将 e_q 和 e_k 相加
        # e_q: [B, H, S, 1]
        # e_k.transpose(-2, -1): [B, H, 1, S]
        # scores: [B, H, S, S]
        scores = e_q + e_k.transpose(-2, -1)
        scores = F.leaky_relu(scores)

        # 应用分层掩码（所有头共享）
        attention_mask_C = attention_mask_C.unsqueeze(1)  # [batch_size, 1, seq_len, seq_len]

        # 使用加性掩码（在logits空间，加性融合更符合理论）
        masked_scores = scores + torch.log(attention_mask_C.clamp(min=1e-10))

        # Softmax和dropout
        attn_weights = F.softmax(masked_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 计算输出
        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        output = self.w_out(context)

        # 残差连接和层归一化
        output = self.layer_norm(output + x)

        return output, affinity_scores
