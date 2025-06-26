import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models.LSTM import LSTMLayer
from models.ProximateAttentionMask import ProximateAttentionMask
from models.RotrayPositionalEmbedding import apply_rotary_pos_emb, RotaryEmbedding
from models.SwiGLUFFN import SwiGLUFFN


class DotProductAttentionLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout, ro_pe):
        super(DotProductAttentionLayer, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # 标准注意力的参数
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

        self.proximate_mask = ProximateAttentionMask(d_model)
        self.ro_pe = ro_pe

    def forward(self, x, padding_mask, prev_affinity=None):
        """前向传播"""
        batch_size, seq_len, _ = x.size()

        # 多头注意力计算
        Q = self.W_Q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # 添加旋转位置编码
        # Shape: [1, 1, seq_len, d_k],（第一个参数QKV都可以）
        cos, sin = self.ro_pe(Q, seq_len=seq_len)
        # Shape: [batch_size, n_heads, seq_len, d_k]
        Q, K = apply_rotary_pos_emb(Q, K, cos, sin)

        # 注意力分数
        # Shape: [batch_size, n_heads, seq_len, seq_len]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 计算邻近注意力掩码（所有头共享）
        attention_mask_C, affinity_scores = self.proximate_mask(x, x, padding_mask, prev_affinity)

        # 给注意力分数应用亲和度掩码（使用乘性掩码）
        # Shape: [batch_size, 1, seq_len, seq_len]
        masked_scores = scores * attention_mask_C.unsqueeze(1)

        # 注意力权重计算和输出（先归一化）
        attn_weights_raw = F.softmax(masked_scores, dim=-1)
        attn_weights = self.dropout(attn_weights_raw)
        context = torch.matmul(attn_weights, V)

        # 将多头结果拼接
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        output = self.W_O(context)

        # 残差连接和层归一化
        output = self.layer_norm(output + x)

        return output, affinity_scores


class Encoder(nn.Module):
    """基于分层注意力的编码器"""
    def __init__(self, d_model, n_heads, n_layers, d_ff, dropout, ro_pe):
        super(Encoder, self).__init__()

        self.n_layers = n_layers
        self.ro_pe = ro_pe

        # 创建多层分层注意力
        self.ha_layers = nn.ModuleList([
            DotProductAttentionLayer(d_model, n_heads, dropout, ro_pe)
            for _ in range(n_layers)
        ])

        # 前馈网络 - 使用Sequential自动处理
        self.ff_layers = nn.ModuleList([
            SwiGLUFFN(d_model, d_ff, d_model)
            for _ in range(n_layers)
        ])

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model)
            for _ in range(n_layers)
        ])

    def forward(self, x, padding_mask):
        """
        前向传播 - 层的循环是必要的，因为每层依赖前一层的affinity_scores
        """
        layer_outputs = []
        affinity_scores = None

        for i in range(self.n_layers):
            # 分层注意力
            x, affinity_scores = self.ha_layers[i](x, padding_mask, affinity_scores)

            # 前馈网络
            ff_output = self.ff_layers[i](x)
            x = self.layer_norms[i](x + ff_output)

            layer_outputs.append({
                'hidden': x,
                'affinity_scores': affinity_scores
            })

        return x, affinity_scores, layer_outputs