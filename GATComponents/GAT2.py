import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """
    一个GAT层的实现
    """
    def __init__(self, in_features, out_features, n_heads,
                 is_concat=True, dropout=0.6, alpha=0.2):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        self.is_concat = is_concat
        self.alpha = alpha

        self.W = nn.Linear(in_features, n_heads * out_features, bias=False)
        nn.init.xavier_uniform_(self.W.weight.data, gain=1.414)

        self.a = nn.Parameter(torch.empty(size=(1, n_heads, 2 * out_features)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.dropout_layer = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        # h: [N, in_features], adj: [N, N]
        # N 是节点数
        N = h.shape[0]

        # 1. 线性变换 (W * h)
        # self.W(h): [N, in_features] -> [N, n_heads * out_features]
        # view:      [N, n_heads * out_features] -> [N, n_heads, out_features]
        z = self.W(h).view(N, self.n_heads, self.out_features)

        # 2. 计算注意力分数 e_ij
        # self.a 的前半部分对应源节点，后半部分对应目标节点
        # z: [N, n_heads, out_features], a_part: [1, n_heads, out_features]
        # (z * a_part).sum: [N, n_heads, out_features] -> [N, n_heads]
        att_self = (z * self.a[:, :, :self.out_features]).sum(dim=-1)
        att_neigh = (z * self.a[:, :, self.out_features:]).sum(dim=-1)

        # 广播相加:
        # att_self.unsqueeze(1): [N, 1, n_heads]
        # att_neigh.unsqueeze(0): [1, N, n_heads]
        # e: [N, N, n_heads]
        e = self.leaky_relu(att_self.unsqueeze(1) + att_neigh.unsqueeze(0))

        # 3. Masked Attention
        zero_vec = -9e15 * torch.ones_like(e)
        # adj.unsqueeze(-1): [N, N] -> [N, N, 1]
        # attention_masked: [N, N, n_heads]
        attention_masked = torch.where(adj.unsqueeze(-1) > 0, e, zero_vec)

        # 4. 归一化和Dropout
        # F.softmax: [N, N, n_heads] -> [N, N, n_heads] (在dim=1上归一化)
        attention = F.softmax(attention_masked, dim=1)
        attention = self.dropout_layer(attention)

        # 5. 特征聚合
        # 这是批处理矩阵乘法 (BMM)
        # attention.permute(2, 0, 1): [n_heads, N, N]
        # z.permute(1, 0, 2):         [n_heads, N, out_features]
        # h_prime (BMM result):       [n_heads, N, out_features]
        h_prime = torch.bmm(attention.permute(2, 0, 1), z.permute(1, 0, 2))

        # 恢复维度顺序
        # h_prime: [n_heads, N, out_features] -> [N, n_heads, out_features]
        h_prime = h_prime.permute(1, 0, 2)

        # 6. 多头结果处理
        if self.is_concat:
            # 拼接: [N, n_heads, out_features] -> [N, n_heads * out_features]
            return h_prime.contiguous().view(N, -1)
        else:
            # 平均: [N, n_heads, out_features] -> [N, out_features]
            return h_prime.mean(dim=1)

    def __repr__(self):
        return f'{self.__class__.__name__}({self.in_features} -> {self.out_features}, n_heads={self.n_heads})'


class GAT(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, n_heads, n_layers,
                 dropout, alpha):
        """
        图注意力网络 (GAT)
        Args:
            in_features (int): 输入特征维度。
            hidden_features (int): 隐藏层中每个注意力头的输出维度。
            out_features (int): 最终输出的维度 (如类别数)。
            n_heads (int): 隐藏层中使用的注意力头数量。
            n_layers (int): GAT 层的总数量。
            dropout (float): Dropout 比率。
            alpha (float): LeakyReLU 的负斜率。
        """
        super(GAT, self).__init__()
        self.dropout_p = dropout
        self.layers = nn.ModuleList()

        if n_layers < 2:
            raise ValueError("Number of layers must be at least 2.")

        # ---- 输入层 ----
        self.layers.append(GATLayer(in_features, hidden_features, n_heads,
                                    is_concat=True, dropout=dropout, alpha=alpha))

        # ---- 隐藏层 ----
        for _ in range(n_layers - 2):
            self.layers.append(GATLayer(n_heads * hidden_features, hidden_features, n_heads,
                                        is_concat=True, dropout=dropout, alpha=alpha))

        # ---- 输出层 (仅当 n_layers > 1 时才需要) ----
        self.layers.append(GATLayer(n_heads * hidden_features, out_features, n_heads,
                                    is_concat=False, dropout=dropout, alpha=alpha))

    def forward(self, x, adj):
        # 遍历除最后一层外的所有层
        for layer in self.layers[:-1]:
            x = F.dropout(x, p=self.dropout_p, training=self.training)
            x = F.elu(layer(x, adj))

        # 处理最后一层（无激活函数）
        x = F.dropout(x, p=self.dropout_p, training=self.training)
        x = self.layers[-1](x, adj)

        return x


# --- 训练示例 ---
def create_dummy_graph_data(num_nodes, num_features, num_classes):
    """创建一个虚拟的图数据用于测试。"""
    print("--- 1. Creating Dummy Graph Data ---")
    X = torch.rand(num_nodes, num_features)
    # 创建一个稀疏的随机邻接矩阵
    adj = (torch.rand(num_nodes, num_nodes) > 0.9).float()
    adj = torch.max(adj, adj.T)  # 保证对称
    adj.fill_diagonal_(1)  # 添加自环
    y_true = torch.randint(0, num_classes, (num_nodes,))
    print(f"Node features shape: {X.shape}")
    print(f"Adjacency matrix shape: {adj.shape}")
    print(f"Labels shape: {y_true.shape}\n")
    return X, adj, y_true


def train(model, X, adj, y_true, epochs, lr, weight_decay):
    """模型的训练主循环。"""
    print("--- 3. Starting Training ---")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()  # 设置为训练模式

        outputs = model(X, adj)
        loss = criterion(outputs, y_true)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 每20个epoch打印一次性能
        if (epoch + 1) % 20 == 0:
            model.eval()  # 设置为评估模式
            with torch.no_grad():
                outputs = model(X, adj)
                _, predicted = torch.max(outputs, 1)
                accuracy = (predicted == y_true).sum().item() / y_true.shape[0]
                print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}, Accuracy: {accuracy:.4f}')

    print("\n--- Training Finished ---")


if __name__ == '__main__':
    # 超参数定义
    params = {
        'n_layers': 4,
        'num_nodes': 100,
        'num_features': 32,
        'num_classes': 10,
        'hidden_features': 16,
        'n_heads': 8,
        'lr': 0.005,
        'weight_decay': 5e-4,
        'epochs': 200,
        'dropout': 0.5,
        'alpha': 0.2
    }

    # 1. 创建数据
    X, adj, y_true = create_dummy_graph_data(
        params['num_nodes'], params['num_features'], params['num_classes']
    )

    # 2. 初始化模型
    print("--- 2. Initializing GAT Model ---")
    model = GAT(
        in_features=params['num_features'],
        hidden_features=params['hidden_features'],
        out_features=params['num_classes'],
        n_heads=params['n_heads'],
        n_layers=params['n_layers'],
        dropout=params['dropout'],
        alpha=params['alpha']
    )
    print(model)
    print("")

    # 3. 训练模型
    train(model, X, adj, y_true, params['epochs'], params['lr'], params['weight_decay'])