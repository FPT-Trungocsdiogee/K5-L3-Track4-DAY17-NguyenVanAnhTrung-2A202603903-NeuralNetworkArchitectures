"""Bước 1 · Mạng nơ-ron "thô": chỉ có tensor, phép nhân ma trận và autograd.

Không nn.Linear, không optimizer, không F.cross_entropy. Bạn viết ba hàm:
  TODO-1a forward()        x -> logits
  TODO-1b cross_entropy()  logits, nhãn -> một số loss
  TODO-1c sgd_step()       cập nhật trọng số bằng tay
"""
import math
import torch
import torch.nn as nn


class RawMLP(nn.Module):
    """784 -> hidden -> 10. Trọng số là tensor thường (bọc nn.Parameter chỉ để train.py đếm và lưu)."""

    def __init__(self, hidden=64):
        super().__init__()
        # Khởi tạo He: phương sai 2/fan_in, để tín hiệu không to dần hay tắt dần qua ReLU
        self.W1 = nn.Parameter(torch.randn(784, hidden) * math.sqrt(2 / 784))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.W2 = nn.Parameter(torch.randn(hidden, 10) * math.sqrt(2 / hidden))
        self.b2 = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        """x: (B, 1, 28, 28) -> logits (B, 10)."""
        # TODO-1a (forward): write your code here (see README).
        x = x.view(x.size(0), -1)  # Flatten the input
        hidden = torch.relu(x @ self.W1 + self.b1)  # First layer
        logits = hidden @ self.W2 + self.b2  # Second layer
        return logits


def cross_entropy(logits, y):
    """Trung bình của -log p(nhãn đúng), với p = softmax(logits).
    Gợi ý: log softmax = logits - logsumexp(logits) (ổn định số hơn là exp rồi chia)."""
    # log p_j = z_j - logsumexp(z): tránh exp() làm tràn số khi logits lớn
    log_z = torch.logsumexp(logits, dim=1, keepdim=True)  # (B, 1)
    log_probs = logits - log_z  # (B, C)
    # Lấy log p của nhãn đúng cho từng mẫu, rồi lấy -log p trung bình trên batch
    picked = log_probs[torch.arange(logits.size(0)), y]  # (B,)
    return -picked.mean()


@torch.no_grad()
def sgd_step(params, lr):
    """Sau loss.backward(): mỗi tham số đi ngược gradient một bước lr, rồi xoá gradient."""
    # TODO-1c (sgd_step): write your code here (see README).
    for param in params:
        param -= lr * param.grad  # Update parameter
        param.grad.zero_()  # Clear gradient
