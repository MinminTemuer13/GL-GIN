import torch.nn as nn

from models.SwiGLUFFN import SwiGLUFFN


class SlotDecoder(nn.Module):
    def __init__(self, hidden_dim, num_slot_labels, dropout_rate): # 新增 use_crf 参数
        """
         Args:
            hidden_dim (int): 输入词元编码的维度 (来自编码器)。
            num_slot_labels (int): 槽位标签的总数 (包括 'O' 标签)。
            dropout_rate (float): Dropout 比率。
        """
        super().__init__()
        self.num_slot_labels = num_slot_labels
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate

        self.emissions_fc = SwiGLUFFN(hidden_dim, hidden_dim * 8 // 3, num_slot_labels)
        # nn.Sequential(
        #     nn.Linear(hidden_dim, hidden_dim // 3),
        #     nn.LeakyReLU(),
        #     nn.Dropout(dropout_rate),
        #     nn.Linear(hidden_dim // 3, num_slot_labels)
        # )

    def forward(self, token_encodings, padding_mask=None):
        """
        计算每个词元对各个槽位标签的 Emissions (Logits)
        """
        # Shape: [batch_size, max_seq_len, num_slot_labels]
        emissions = self.emissions_fc(token_encodings)

        return emissions