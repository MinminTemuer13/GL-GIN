import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DualStreamGATLayer(nn.Module):
    """
    一个为"意图-槽位"双流图设计的异构图注意力层。
    它接收一个序列，为每个词元创建意图和槽位两种节点，
    并通过四种关系（i2i, s2s, i2s, s2i）进行信息聚合。
    """

    def __init__(self, in_features, hidden_dim, n_heads=8, dropout=0.1):
        """
        Args:
            in_features (int): 输入词元嵌入的维度。
            hidden_dim (int): 意图和槽位节点的内部表示维度。
            n_heads (int): 多头注意力的头数。
            dropout (float): Dropout比率。
        """
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"

        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        # 1. 初始投影：将输入词元分别映射到意图和槽位的初始空间
        self.intent_proj = nn.Linear(in_features, hidden_dim)
        self.slot_proj = nn.Linear(in_features, hidden_dim)

        # 2. 为四种关系定义独立的Q,K,V投影矩阵
        #    使用ModuleDict来清晰地管理这些关系特定的参数
        relations = ['i2i', 's2s', 'i2s', 's2i']
        self.w_q = nn.ModuleDict({rel: nn.Linear(hidden_dim, hidden_dim) for rel in relations})
        self.w_k = nn.ModuleDict({rel: nn.Linear(hidden_dim, hidden_dim) for rel in relations})
        self.w_v = nn.ModuleDict({rel: nn.Linear(hidden_dim, hidden_dim) for rel in relations})

        # 3. 聚合后的输出层
        self.fc_intent = nn.Linear(hidden_dim, hidden_dim)
        self.fc_slot = nn.Linear(hidden_dim, hidden_dim)

        # 4. 正则化
        self.dropout = nn.Dropout(dropout)
        self.norm_intent = nn.LayerNorm(hidden_dim)
        self.norm_slot = nn.LayerNorm(hidden_dim)

    def _attention(self, q, k, v):
        """
        标准的缩放点积多头注意力计算。
        q, k, v: [B, n_heads, N, head_dim]
        """
        B, _, N, _ = q.shape
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 注意力归一化
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 聚合Value
        output = torch.matmul(attn_weights, v)  # [B, n_heads, N, head_dim]
        return output

    def forward(self, h):
        # h: [B, N, in_features]
        B, N, _ = h.shape

        # 步骤 1: 获得意图和槽位的初始节点表示
        h_intent_initial = self.intent_proj(h)  # [B, N, hidden_dim]
        h_slot_initial = self.slot_proj(h)  # [B, N, hidden_dim]

        # 准备Q, K, V
        # source_nodes -> target_nodes
        # 意图节点作为目标，从所有节点聚合信息
        q_i_from_i = self.w_q['i2i'](h_intent_initial)
        k_i_for_i = self.w_k['i2i'](h_intent_initial)
        v_i_for_i = self.w_v['i2i'](h_intent_initial)

        q_i_from_s = self.w_q['s2i'](h_intent_initial)  # 意图节点是Query
        k_s_for_i = self.w_k['s2i'](h_slot_initial)  # 槽位节点是Key
        v_s_for_i = self.w_v['s2i'](h_slot_initial)  # 槽位节点是Value

        # 槽位节点作为目标，从所有节点聚合信息
        q_s_from_s = self.w_q['s2s'](h_slot_initial)
        k_s_for_s = self.w_k['s2s'](h_slot_initial)
        v_s_for_s = self.w_v['s2s'](h_slot_initial)

        q_s_from_i = self.w_q['i2s'](h_slot_initial)  # 槽位节点是Query
        k_i_for_s = self.w_k['i2s'](h_intent_initial)  # 意图节点是Key
        v_i_for_s = self.w_v['i2s'](h_intent_initial)  # 意图节点是Value

        # 步骤 2: 为每个关系计算注意力聚合结果
        # [B, N, hidden_dim] -> [B, n_heads, N, head_dim]
        def calculate_agg(q, k, v):
            q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            agg = self._attention(q, k, v)
            return agg.transpose(1, 2).contiguous().view(B, N, self.hidden_dim)

        # 意图节点的更新来源
        agg_i_from_i = calculate_agg(q_i_from_i, k_i_for_i, v_i_for_i)
        agg_i_from_s = calculate_agg(q_i_from_s, k_s_for_i, v_s_for_i)

        # 槽位节点的更新来源
        agg_s_from_s = calculate_agg(q_s_from_s, k_s_for_s, v_s_for_s)
        agg_s_from_i = calculate_agg(q_s_from_i, k_i_for_s, v_i_for_s)

        # 步骤 3: 聚合来自不同关系的信息
        # 这里我们简单地将来自不同源的信息相加，也可以选择拼接(concat)
        h_intent_updated = self.fc_intent(agg_i_from_i + agg_i_from_s)
        h_slot_updated = self.fc_slot(agg_s_from_s + agg_s_from_i)

        # 步骤 4: 残差连接和层归一化 (类似Transformer Block)
        h_intent_final = self.norm_intent(h_intent_initial + self.dropout(h_intent_updated))
        h_slot_final = self.norm_slot(h_slot_initial + self.dropout(h_slot_updated))

        return h_intent_final, h_slot_final


# --- 使用示例 ---
if __name__ == '__main__':
    # 模拟输入数据
    batch_size = 4
    seq_len = 10  # 句子长度为10个词元
    input_dim = 128  # 每个词元的嵌入维度

    # 随机生成一个批次的序列数据
    input_sequence = torch.rand(batch_size, seq_len, input_dim)

    # 初始化我们的双流GAT层
    dual_gat_layer = DualStreamGATLayer(
        in_features=input_dim,
        hidden_dim=256,  # 内部处理维度
        n_heads=8
    )

    print("输入序列形状:", input_sequence.shape)

    # 前向传播
    intent_output, slot_output = dual_gat_layer(input_sequence)

    print("\n--- 模型结构 ---")
    print(dual_gat_layer)

    print("\n--- 输出结果 ---")
    print("更新后的意图节点表示形状:", intent_output.shape)
    print("更新后的槽位节点表示形状:", slot_output.shape)

    # 验证输出维度是否正确
    assert intent_output.shape == (batch_size, seq_len, 256)
    assert slot_output.shape == (batch_size, seq_len, 256)
    print("\n维度校验通过！")