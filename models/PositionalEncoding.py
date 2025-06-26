import math
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """
    绝对位置编码层
    为输入的嵌入序列添加位置信息。使用正弦和余弦函数。
    """
    def __init__(self, d_model, max_len):
        """
        参数:
            d_model (int): 模型的维度，即词嵌入的维度。
            max_len (int): 预期的最大序列长度。默认为 5000。
            dropout_p (float): Dropout 的概率。默认为 0.1。
        """
        super().__init__()

        # 创建一个足够长的位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        # position 的形状是 (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term 的计算: 1 / (10000^(2i / d_model))
        # 2i 的范围是 [0, 2, ..., d_model-2]
        # (d_model // 2)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # pe[:, 0::2] 表示所有行的偶数索引列
        pe[:, 0::2] = torch.sin(position * div_term)
        # pe[:, 1::2] 表示所有行的奇数索引列
        if d_model % 2 != 0: # 如果d_model是奇数，最后一个维度无法应用cos
            pe[:, 1::2] = torch.cos(position * div_term[:-1]) # 少取一个div_term
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        # 将 pe 增加一个 batch 维度，并注册为 buffer
        # buffer 是模型的一部分，会被保存和加载，但不是可训练参数
        self.register_buffer('pe', pe.unsqueeze(0)) # shape: (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数: x (torch.Tensor): 输入的词嵌入张量，形状为 (batch_size, seq_len, d_model)。
        返回: torch.Tensor: 添加了位置编码的嵌入张量，形状为 (batch_size, seq_len, d_model)。
        """
        # x.size(1) 是当前输入的序列长度 seq_len
        # self.pe 的形状是 (1, max_len, d_model)
        # self.pe[:, :x.size(1), :] 会取出 (1, seq_len, d_model) 的部分
        # 与 x (batch_size, seq_len, d_model) 的相加利用了 PyTorch 的广播机制
        return x + self.pe[:, :x.size(1), :]