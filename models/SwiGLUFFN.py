import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        # 如果没有指定 hidden_features 和 out_features，就默认它们与 in_features 相同
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        # 定义三个线性层
        # w1 和 w3 对应公式中的 W 和 V
        # w2 对应公式中的 W₂
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, out_features)
        self.w3 = nn.Linear(in_features, hidden_features)

    def forward(self, x):
        # x -> (batch_size, seq_len, in_features)

        # 通过 w1 并应用 Swish (F.silu)
        swish_output = F.silu(self.w1(x))

        # 通过 w3 作为门
        gate_output = self.w3(x)

        # 逐元素相乘
        gated_output = swish_output * gate_output  # (batch_size, seq_len, hidden_features)

        # 通过 w2 压缩回原始维度
        output = self.w2(gated_output)  # (batch_size, seq_len, out_features)

        return output