import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from models.LSTM import LSTMLayer
from models.ProximateAttentionMask import ProximateAttentionMask
from models.RotrayPositionalEmbedding import apply_rotary_pos_emb, RotaryEmbedding
from models.SwiGLUFFN import SwiGLUFFN


class HeterogeneousInterGATLayer(nn.Module):
    """
    一个为"意图-槽位"双流图设计的异构图注意力层。
    它接收一个序列，为每个词元创建意图和槽位两种节点，
    并通过四种关系（i2i, s2s, i2s, s2i）进行信息聚合。
    """
    def __init__(self, hidden_dim, n_heads, dropout, ro_pe):
        """
        Args:
            hidden_dim (int): 意图和槽位节点的内部表示维度。
            n_heads (int): 多头注意力的头数。
            dropout (float): Dropout比率。
        """
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"

        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        # 旋转位置编码
        self.ro_pe = ro_pe

        # 1. 为四种关系定义独立的Q,K,V投影矩阵
        #    使用ModuleDict来清晰地管理这些关系特定的参数
        relations = ['i2i', 's2s', 'i2s', 's2i']
        self.w_q = nn.ModuleDict({rel: nn.Linear(hidden_dim, hidden_dim) for rel in relations})
        self.w_k = nn.ModuleDict({rel: nn.Linear(hidden_dim, hidden_dim) for rel in relations})
        self.w_v = nn.ModuleDict({rel: nn.Linear(hidden_dim, hidden_dim) for rel in relations})

        # 2. 邻近注意力掩码
        self.proximate_masks = nn.ModuleDict({rel: ProximateAttentionMask(hidden_dim) for rel in relations})

        # 3. 聚合后的输出层
        self.fc_intent = nn.Linear(hidden_dim, hidden_dim)
        self.fc_slot = nn.Linear(hidden_dim, hidden_dim)

        # 4. 其它
        self.dropout = nn.Dropout(dropout)

        self.norm_intent_1 = nn.LayerNorm(hidden_dim)
        self.norm_slot_1 = nn.LayerNorm(hidden_dim)

        self.ffn_intent = SwiGLUFFN(hidden_dim, hidden_dim * 8 // 3, hidden_dim)
        self.ffn_slot = SwiGLUFFN(hidden_dim, hidden_dim * 8 // 3, hidden_dim)

        self.norm_intent_2 = nn.LayerNorm(hidden_dim)
        self.norm_slot_2 = nn.LayerNorm(hidden_dim)


    def _attention(self, q, k, v, affinity_mask):
        """
        标准的缩放点积多头注意力计算。
        q, k, v: [B, n_heads, N, head_dim]
        """
        B, _, N, _ = q.shape

        # 添加旋转位置编码
        # Shape: [1, 1, N, head_dim],（第一个参数QKV都可以）
        cos, sin = self.ro_pe(q, seq_len=N)
        # Shape: [B, n_heads, N, head_dim]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 给注意力分数应用亲和度掩码（使用乘性掩码）
        # Shape: [batch_size, 1, seq_len, seq_len]
        masked_scores = scores * affinity_mask.unsqueeze(1)

        # 注意力权重计算和输出（先归一化）
        attn_weights = F.softmax(masked_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 聚合Value
        output = torch.matmul(attn_weights, v)  # [B, n_heads, N, head_dim]
        return output

    def forward(self, h_intent, h_slot, padding_mask, prev_affinities=None):
        # h_intent_initial: [B, N, in_features]
        # h_slot_initial: [B, N, in_features]
        B, N, _ = h_intent.shape

        # 准备Q, K, V
        # source_nodes -> target_nodes
        # 意图节点作为目标，从所有节点聚合信息
        q_i_from_i = self.w_q['i2i'](h_intent)
        k_i_for_i = self.w_k['i2i'](h_intent)
        v_i_for_i = self.w_v['i2i'](h_intent)

        q_i_from_s = self.w_q['s2i'](h_intent)  # 意图节点是Query
        k_s_for_i = self.w_k['s2i'](h_slot)  # 槽位节点是Key
        v_s_for_i = self.w_v['s2i'](h_slot)  # 槽位节点是Value

        # 槽位节点作为目标，从所有节点聚合信息
        q_s_from_s = self.w_q['s2s'](h_slot)
        k_s_for_s = self.w_k['s2s'](h_slot)
        v_s_for_s = self.w_v['s2s'](h_slot)

        q_s_from_i = self.w_q['i2s'](h_slot)  # 槽位节点是Query
        k_i_for_s = self.w_k['i2s'](h_intent)  # 意图节点是Key
        v_i_for_s = self.w_v['i2s'](h_intent)  # 意图节点是Value

        # 步骤 2: 为每个关系计算注意力聚合结果
        # [B, N, hidden_dim] -> [B, n_heads, N, head_dim]
        def calculate_agg(q, k, v, affinity_mask):
            q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            agg = self._attention(q, k, v, affinity_mask)
            return agg.transpose(1, 2).contiguous().view(B, N, self.hidden_dim)

        # 计算临近注意力掩码
        proximate_mask_i_from_i, prev_affinities['i2i'] = (
            self.proximate_masks['i2i'](h_intent, h_intent, padding_mask, prev_affinities['i2i']))
        proximate_mask_i_from_s, prev_affinities['s2i'] = (
            self.proximate_masks['s2i'](h_intent, h_slot, padding_mask, prev_affinities['s2i']))
        proximate_mask_s_from_i, prev_affinities['i2s'] = (
            self.proximate_masks['i2s'](h_slot, h_intent, padding_mask, prev_affinities['i2s']))
        proximate_mask_s_from_s, prev_affinities['s2s'] = (
            self.proximate_masks['s2s'](h_slot, h_slot, padding_mask, prev_affinities['s2s']))

        # 意图节点的更新来源
        agg_i_from_i = calculate_agg(q_i_from_i, k_i_for_i, v_i_for_i, proximate_mask_i_from_i)
        agg_i_from_s = calculate_agg(q_i_from_s, k_s_for_i, v_s_for_i, proximate_mask_i_from_s)

        # 槽位节点的更新来源
        agg_s_from_s = calculate_agg(q_s_from_s, k_s_for_s, v_s_for_s, proximate_mask_s_from_s)
        agg_s_from_i = calculate_agg(q_s_from_i, k_i_for_s, v_i_for_s, proximate_mask_s_from_i)

        # 步骤 3: 聚合来自不同关系的信息
        h_intent_updated = self.fc_intent(agg_i_from_i + agg_i_from_s)
        h_slot_updated = self.fc_slot(agg_s_from_s + agg_s_from_i)

        # 步骤 4: 残差连接和层归一化
        h_intent = self.norm_intent_1(h_intent + self.dropout(h_intent_updated))
        h_slot = self.norm_slot_1(h_slot + self.dropout(h_slot_updated))

        # 步骤 5：残差连接和前馈神经网络
        intent_ffn_output = self.ffn_intent(h_intent)
        slot_ffn_output = self.ffn_slot(h_slot)

        h_intent = self.norm_intent_2(h_intent + self.dropout(intent_ffn_output))
        h_slot = self.norm_slot_2(h_slot + self.dropout(slot_ffn_output))

        return h_intent, h_slot, prev_affinities


class InteractionGATModule(nn.Module):
    """
    一个完整的、由多个DualStreamGATBlock堆叠而成的编码器。
    """
    def __init__(self, hidden_dim, num_layers, n_heads, dropout, ro_pe):
        super().__init__()
        # 1. 旋转位置编码
        self.ro_pe = ro_pe

        # 2. 堆叠多个GAT交互层
        self.num_layers = num_layers
        self.heterogeneousLayers = nn.ModuleList(
            [HeterogeneousInterGATLayer(hidden_dim, n_heads, dropout, ro_pe) for _ in range(num_layers)]
        )

    def forward(self, h_intent, h_slot, padding_mask, initial_affinity_scores=None):
        # h: [B, N, in_features]
        affinity_scores = {
            'i2i': initial_affinity_scores,
            's2i': initial_affinity_scores,
            'i2s': initial_affinity_scores,
            's2s': initial_affinity_scores
        }

        # 步骤 2: 依次通过每个交互块
        for layer in self.heterogeneousLayers:
            h_intent, h_slot, affinity_scores = layer(h_intent, h_slot, padding_mask, affinity_scores)

        return h_intent, h_slot