import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# 为了清晰起见，我们将 Per-Head 版本放在一个新类中
class ProximateBilinearAttentionPerHead(nn.Module):
    """
    采用双线性注意力的分层注意力实现。
    关键特性: 每个注意力头 (head) 都拥有自己独立的双线性变换矩阵 W_h,
    从而最大化每个头的表达能力。
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super(ProximateBilinearAttentionPerHead, self).__init__()
        # ... (其他初始化代码与之前完全相同) ...
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.W_Q_prime = nn.Linear(d_model, d_model)
        self.W_K_prime = nn.Linear(d_model, d_model)
        self.W_bilinear_prime = nn.Linear(d_model, d_model, bias=False)

        # --- 主要修改: 为每个头创建独立的双线性参数 ---
        # 创建一个可学习的参数，形状为 [n_heads, d_k, d_k]
        # 这相当于为 n_heads 个头，每个头都创建一个 d_k x d_k 的矩阵
        self.W_bilinear_per_head = nn.Parameter(torch.empty(n_heads, self.d_k, self.d_k))
        # 对参数进行合理的初始化
        nn.init.kaiming_uniform_(self.W_bilinear_per_head, a=math.sqrt(5))
        # --- 结束修改 ---

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        self.scale = math.sqrt(d_model)
        self.scale_head = math.sqrt(self.d_k)

    # compute_neighboring_scores, _compute_affinity_scores, _build_attention_mask
    # 这些方法与 ProximateBilinearAttention 中完全相同，此处省略以保持简洁。
    # ... (将之前版本的这三个方法复制到这里) ...
    def compute_neighboring_scores(self, x):
        """计算相邻token之间的注意力分数 (使用双线性变换)"""
        q_prime = self.W_Q_prime(x)
        k_prime = self.W_K_prime(x)
        q_prime_transformed = self.W_bilinear_prime(q_prime)
        scores_forward = torch.sum(q_prime_transformed[:, :-1] * k_prime[:, 1:], dim=-1) / self.scale
        scores_backward = torch.sum(q_prime_transformed[:, 1:] * k_prime[:, :-1], dim=-1) / self.scale
        return scores_forward, scores_backward

    @staticmethod
    def _compute_affinity_scores(scores_forward, scores_backward, prev_affinity=None):
        affinity_forward = F.softmax(scores_forward, dim=-1)
        affinity_backward = F.softmax(scores_backward, dim=-1)
        affinity_scores = (affinity_forward + affinity_backward) / 2
        if prev_affinity is not None:
            affinity_scores = prev_affinity + (1 - prev_affinity) * affinity_scores
        return affinity_scores

    @staticmethod
    def _build_attention_mask(affinity_scores, seq_len):
        batch_size, device = affinity_scores.size(0), affinity_scores.device
        log_affinity = torch.log(affinity_scores.clamp(min=1e-10))
        padded_log = F.pad(log_affinity, (1, 0), value=0.0)
        cumsum_log = torch.cumsum(padded_log, dim=1)
        log_diff = cumsum_log.unsqueeze(1) - cumsum_log.unsqueeze(2)
        triu_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        mask = torch.eye(seq_len, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        mask = mask.masked_scatter(triu_mask.unsqueeze(0), torch.exp(log_diff)[triu_mask.unsqueeze(0)])
        mask = mask + mask.transpose(1, 2) - torch.diag_embed(mask.diagonal(dim1=-2, dim2=-1))
        return mask

    def forward(self, x, prev_affinity=None):
        batch_size, seq_len, _ = x.size()

        scores_forward, scores_backward = self.compute_neighboring_scores(x)
        affinity_scores = self._compute_affinity_scores(scores_forward, scores_backward, prev_affinity)
        attention_mask_C = self._build_attention_mask(affinity_scores, seq_len)

        Q = self.W_Q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # --- 主要修改: 使用 einsum 实现 per-head 的双线性变换 ---
        # 原始Q: [batch_size, n_heads, seq_len, d_k] -> 'bhsd'
        # 权重 W: [n_heads, d_k, d_k] -> 'hdo' (o for output_dim)
        # 目标 Q_transformed: [batch_size, n_heads, seq_len, d_k] -> 'bhso'
        Q_transformed = torch.einsum('bhsd,hdo->bhso', Q, self.W_bilinear_per_head)

        # 计算分数: (Q * W_h)^T * K
        scores = torch.matmul(Q_transformed, K.transpose(-2, -1)) / self.scale_head
        # --- 结束修改 ---

        attention_mask_C = attention_mask_C.unsqueeze(1)
        masked_scores = scores * attention_mask_C

        attn_weights = F.softmax(masked_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = torch.matmul(attn_weights, V)

        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.W_O(context)
        output = self.layer_norm(output + x)

        return output, affinity_scores