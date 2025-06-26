import torch
import torch.nn as nn
import torch.nn.functional as F

from models.SwiGLUFFN import SwiGLUFFN


class IntentDecoder(nn.Module):
    def __init__(self, hidden_dim, num_intents, dropout_rate):
        """
        Args:
            hidden_dim (int): 输入token编码的维度。
            num_intents (int): 可能的意图数量 (K)。
            dropout_rate (float): Dropout 比率。
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_intents = num_intents
        self.dropout = nn.Dropout(dropout_rate)

        # 1. 注意力网络
        self.attention_net = SwiGLUFFN(hidden_dim, hidden_dim // 3, 1)
        # nn.Sequential(
        #     nn.Linear(hidden_dim, hidden_dim // 3),
        #     nn.LeakyReLU(),
        #     nn.Linear(hidden_dim // 3, 1)
        # )

        # 2. 意图强度预测器
        self.intent_predictor = nn.Linear(hidden_dim, num_intents)
        # SwiGLUFFN(hidden_dim, hidden_dim // 3, num_intents)


    def forward(self, token_hidden_states, padding_mask):
        token_hidden_states = self.dropout(token_hidden_states)

        # --- Step 1: 计算注意力权重 ---
        attention_logits = self.attention_net(token_hidden_states).squeeze(-1) # [batch, seq_len]
        attention_logits.masked_fill_(padding_mask, -1e9) # Mask Padding
        attention_weights = F.softmax(attention_logits, dim=1) # [batch, seq_len]

        # --- Step 2: 加权聚合 hidden_states ---
        # [batch, seq_len, hidden_dim] * [batch, seq_len, 1] -> [batch, seq_len, hidden_dim]
        weighted_logits = token_hidden_states * attention_weights.unsqueeze(-1)
        # 在 seq_len 维度上求和，得到最终的句子级 logits
        sentence_representation = torch.sum(weighted_logits, dim=1)  # [batch, hidden_dim]
        sentence_logits = self.intent_predictor(sentence_representation) # [batch, hidden_dim]

        # --- Step 3: [优化] 计算概率值（用于推理预测） ---
        sentence_probs = torch.sigmoid(sentence_logits)

        # --- Step 4: [优化] 计算 per-token 意图概率值（用于正则化损失） ---
        logits_per_token = self.intent_predictor(token_hidden_states)
        probs_per_token = torch.sigmoid(logits_per_token)

        return sentence_logits, sentence_probs, probs_per_token