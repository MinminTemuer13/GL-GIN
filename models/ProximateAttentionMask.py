import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ProximateAttentionMask(nn.Module):
    """
    采用双线性注意力机制的分层注意力实现，以增强亲和关系提取能力。
    """
    def __init__(self, d_model):
        super(ProximateAttentionMask, self).__init__()
        self.d_model = d_model

        # 用于计算邻近注意力分数的参数
        self.W_Q_prime = nn.Linear(d_model, d_model)
        self.W_K_prime = nn.Linear(d_model, d_model)

        # 用于邻近分数计算的双线性变换矩阵 (作用于 d_model)
        self.W_bilinear_prime = nn.Linear(d_model, d_model, bias=False)

        # 缩放因子
        self.scale = math.sqrt(d_model)  # 用于邻近分数

    def compute_neighboring_scores(self, x_q, x_k):
        """
        计算相邻token之间的注意力分数 (使用双线性变换)
        """
        batch_size, seq_len, _ = x_q.size()

        # 计算查询和键
        q_prime = self.W_Q_prime(x_q)  # [batch_size, seq_len, d_model]
        k_prime = self.W_K_prime(x_k)  # [batch_size, seq_len, d_model]

        q_bilinear = self.W_bilinear_prime(q_prime)

        # 前向分数: s_{i,i+1} = (x_i * W'_Q) · W'_bilinear · (x_{i+1} * W'_K) / scale
        scores_forward = torch.sum(
            q_bilinear[:, :-1] * k_prime[:, 1:],
            dim=-1
        ) / self.scale  # [batch_size, seq_len-1]

        # 后向分数: s_{i+1,i} = (x_{i+1} * W'_Q) · W'_bilinear · (x_i * W'_K) / scale
        scores_backward = torch.sum(
            q_bilinear[:, 1:] * k_prime[:, :-1],
            dim=-1
        ) / self.scale  # [batch_size, seq_len-1]

        return scores_forward, scores_backward

    @staticmethod
    def _compute_affinity_scores(scores_forward, scores_backward, padding_mask, prev_affinity=None):
        """
        计算亲和度分数：â_{i,i+1} = (softmax(s_{i,i+1}) + softmax(s_{i+1,i})) / 2
        Args:
            query_padding_mask, key_padding_mask: [B, S], True if padding
            scores_forward/backward: [B, S-1]
        """
        pad_mask = padding_mask[:, :-1] | padding_mask[:, 1:]

        # Mask scores BEFORE softmax
        scores_forward_masked = scores_forward.masked_fill(pad_mask, -1e9)
        scores_backward_masked = scores_backward.masked_fill(pad_mask, -1e9)

        # 分别沿序列维度（dim = -1）计算Softmax
        # affinity_forward = F.softmax(scores_forward_masked, dim=-1)
        # affinity_backward = F.softmax(scores_backward_masked, dim=-1)
        affinity_forward = torch.sigmoid(scores_forward_masked)
        affinity_backward = torch.sigmoid(scores_backward_masked)

        # 平均
        affinity_scores = (affinity_forward + affinity_backward) / 2

        # 考虑多层亲和度的计算，确保层间单调递增
        if prev_affinity is not None:
            # affinity_scores = prev_affinity + (1 - prev_affinity) * affinity_scores
            affinity_scores = prev_affinity / 2 + affinity_scores / 2
            # affinity_scores = (prev_affinity + 1) * affinity_scores / 2
            # affinity_scores = F.softmax(prev_affinity + affinity_scores, dim=-1)

        return affinity_scores

    @staticmethod
    def _build_attention_mask(affinity_scores, seq_len, padding_mask):
        """
        完全向量化的注意力掩码构建
        Args:
            affinity_scores: [B, S-1], is ~0 for padded segments
            query_padding_mask, key_padding_mask: [B, S], True if padding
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

        # 增加安全措施，避免梯度爆炸
        LOG_CLAMP_VALUE = 80.0
        log_diff = torch.clamp(log_diff, max=LOG_CLAMP_VALUE)

        # 创建上三角掩码
        triu_mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        # 初始化为单位矩阵
        mask = torch.eye(seq_len, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        # 在上三角部分应用exp(log_diff)
        mask_upper_values = torch.exp(log_diff)
        mask = torch.where(triu_mask.unsqueeze(0), mask_upper_values, mask)
        # 对称化
        mask = mask + mask.transpose(1, 2) - torch.diag_embed(mask.diagonal(dim1=-2, dim2=-1))
        # At this point, mask_C should have ~0 for padded rows/cols due to the ~0 in affinity_scores.

        # 显式应用 padding mask 作为最终保障
        validness = ~padding_mask  # True 表示非 padding
        # valid_matrix[b, i, j] is True if row i AND col j are both valid (non-padding)
        valid_matrix = validness.unsqueeze(2) & validness.unsqueeze(1)
        # 将 mask_C 中对应 padding 的行或列的元素乘以 0，其他乘以 1
        mask = mask * valid_matrix.type_as(mask)

        # Size: [batch_size, seq_len, seq_len]
        return mask

    def forward(self, x_q, x_k, padding_mask, prev_affinity=None):
        """前向传播"""
        batch_size, seq_len, _ = x_q.size()

        # 1. 计算双向邻近分数 (双线性计算)
        scores_forward, scores_backward = self.compute_neighboring_scores(x_q, x_k)

        # 2. 计算亲和度分数
        affinity_scores = self._compute_affinity_scores(
            scores_forward, scores_backward,
            padding_mask, prev_affinity
        )

        # 3. 构建注意力掩码
        attention_mask_C = self._build_attention_mask(
            affinity_scores, seq_len, padding_mask
        )

        return attention_mask_C, affinity_scores