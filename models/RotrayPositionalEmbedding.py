import torch
import torch.nn as nn
import math

class RotaryEmbedding(nn.Module):
    """
    旋转位置编码 (RoPE) 模块。
    这个模块计算并缓存 RoPE 所需的 cos 和 sin 值。
    其 forward 方法返回适用于特定序列长度和设备的 cos/sin 值。
    """
    def __init__(self, dim, max_position_embeddings=2048, base=10000.0, device=None):
        super().__init__()
        self.dim = dim # head_dim (d_k)
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # 计算 inv_freq (theta_i)^(-1)
        # inv_freq 的形状是 (dim / 2)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # 预计算 cos 和 sin 缓存
        self._set_cos_sin_cache(seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.float32)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype) # 位置 [0, 1, ..., seq_len-1]

        # freqs 的形状是 (seq_len, dim / 2)
        freqs = torch.outer(t, self.inv_freq) # 等价于 t[:, None] * self.inv_freq[None, :]

        # emb 的形状是 (seq_len, dim)，通过拼接 freqs 得到 (m*theta_0, m*theta_1, ..., m*theta_d/2-1, m*theta_0, ...)
        # 这是为了配合 rotate_half 操作，使得可以直接用 (q * cos) + (rotate_half(q) * sin)
        emb = torch.cat((freqs, freqs), dim=-1) # 形状 (seq_len, dim)

        # 缓存 cos 和 sin，形状为 (1, 1, seq_len, dim) 以便广播
        # [None, None, :, :] 将 (seq_len, dim) 变为 (1, 1, seq_len, dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: 任何张量，主要用于获取 device 和 dtype，例如 Q 或 K
        # seq_len: 当前批次的实际序列长度
        if seq_len is None:
            seq_len = x.shape[-2] # 假设 x 是 [bs, num_heads, seq_len, head_dim]

        # 如果请求的 seq_len 大于缓存，或设备/类型不匹配，则重新计算（或报错/扩展）
        # 为简单起见，这里假设 seq_len <= self.max_seq_len_cached
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
            # raise ValueError(
            #     f"Sequence length {seq_len} exceeds max_seq_len_cached {self.max_seq_len_cached}"
            # )

        # 返回切片后的 cos 和 sin，确保它们在正确的设备和类型上
        # 形状: (1, 1, seq_len, dim)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(device=x.device, dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(device=x.device, dtype=x.dtype),
        )


def rotate_half(x):
    """
    将输入张量的最后一个维度分成两半，交换它们并将第一半取反。
    例如 x = [x1, x2, x3, x4] 变为 [-x3, -x4, x1, x2]
    x: 输入张量，形状 (..., dim)
    """
    x1 = x[..., : x.shape[-1] // 2]  # 前一半
    x2 = x[..., x.shape[-1] // 2 :] # 后一半
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """
    将旋转位置编码应用于 Query 和 Key 张量。
    参数:
        q (torch.Tensor): Query 张量，形状 (batch_size, num_heads, seq_len, head_dim)
        k (torch.Tensor): Key 张量，形状 (batch_size, num_heads, seq_len, head_dim)
        cos (torch.Tensor): 预计算的余弦值。
                           期望形状 (1, 1, seq_len, head_dim) 或可广播至此。
        sin (torch.Tensor): 预计算的正弦值。
                           期望形状 (1, 1, seq_len, head_dim) 或可广播至此。
    返回:
        torch.Tensor: 旋转后的 Query 张量。
        torch.Tensor: 旋转后的 Key 张量。
    """
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed