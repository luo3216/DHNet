import torch
import torch.nn.functional as F


class MaskedAttention:
    def __init__(self, feature_dim, local_window):
        self.feature_dim = feature_dim
        self.local_window = local_window
        # self.query_layer = torch.nn.Linear(feature_dim, feature_dim)
        # self.key_layer = torch.nn.Linear(feature_dim, feature_dim)
        # self.value_layer = torch.nn.Linear(feature_dim, feature_dim)


    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        q = self.query_layer(x)
        k = self.key_layer(x)
        v = self.value_layer(x)

        # 创建局部遮蔽矩阵
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=self.local_window // 2 + 1) + \
               torch.tril(torch.ones(seq_len, seq_len), diagonal=-self.local_window // 2 - 1)
        mask = mask.bool().to(x.device)  # 转为布尔类型并移至设备

        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.feature_dim, dtype=torch.float32))
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)

        # 应用注意力权重
        output = torch.matmul(attention_weights, v)

        return output.squeeze(0)


# 示例代码
if __name__ == "__main__":
    batch_size = 50
    seq_len = 256
    feature_dim = 384
    local_window = 16

    input_tensor = torch.randn(batch_size, seq_len, feature_dim)

    # 初始化MaskedAttention类
    masked_attention = MaskedAttention(feature_dim, local_window)

    # 使用masked_attention的forward方法
    output = masked_attention.forward(input_tensor)

    print("Input shape:", input_tensor.shape)
    print("Output shape:", output.shape)
